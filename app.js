(() => {
  "use strict";

  let DATA;
  try {
    DATA = JSON.parse(document.getElementById("gml-pai-data").textContent);
  } catch (e) {
    const m = document.getElementById("main-content");
    if (m) m.innerHTML = '<div class="card-editorial rounded-2xl p-8 text-center text-sm text-rose-900">Failed to initialize embedded assessment dataset. Please reload the page.</div>';
    return;
  }
  const CORE_DIMS = ["C1", "C2", "C3", "C4", "C5", "C6"];
  const DIM_IDX = { C1: 0, C2: 1, C3: 2, C4: 3, C5: 4, C6: 5 };
  const OFFSCALE = new Set([98, 99, -1, 8, 9, 88, 999]);

  const ITEMS_BY_ID = {};
  const CORE_BY_DIM = { C1: [], C2: [], C3: [], C4: [], C5: [], C6: [] };
  const TIER3_BY_DIM = {};
  for (const it of DATA.items) {
    ITEMS_BY_ID[it.id] = it;
    if (it.tier === "Tier 1 Core" && CORE_BY_DIM[it.dim]) CORE_BY_DIM[it.dim].push(it);
    else if (it.tier === "Tier 1 Pilot Reserve") { /* pooled via DATA.items in CAT */ }
    else {
      if (!TIER3_BY_DIM[it.dim]) TIER3_BY_DIM[it.dim] = [];
      TIER3_BY_DIM[it.dim].push(it);
    }
  }

  const PARTIES_BY_COUNTRY = {};
  for (const p of DATA.parties) {
    if (!PARTIES_BY_COUNTRY[p.c]) PARTIES_BY_COUNTRY[p.c] = [];
    PARTIES_BY_COUNTRY[p.c].push(p);
  }

  // ==================== UI COPY (EN) ====================
  const I18N = {
    en: {
      precLevels: ["Building", "Good", "High", "Very High"],
      nextBtn: "Next →",
      calcBtn: "See My Results →",
      noOpinion: "No opinion",
      skipQ: "Skip",
      agreeLabels: ["Strongly Disagree", "Disagree", "Mixed / Balanced", "Agree", "Strongly Agree"],
      fcLabels: ["Strongly A", "Lean A", "Balanced (Both)", "Lean B", "Strongly B"],
      allRegions: "All Regions",
      dims: {
        C1: { name: "Economy & Markets", left: "Free Market", right: "Redistribution" },
        C2: { name: "Culture & Belonging", left: "Traditional", right: "Secular & Pluralist" },
        C3: { name: "Governance & Liberty", left: "Strong Executive", right: "Checks & Liberty" },
        C4: { name: "Institutional Style", left: "Institutional Trust", right: "Populist Voice" },
        C5: { name: "Social Order & Status", left: "Egalitarian", right: "Status & Hierarchy" },
        C6: { name: "Climate & Growth", left: "Growth First", right: "Climate Priority" },
      },
      stances: { strongly: "Strongly", moderately: "Moderately", leaning: "Leaning", balanced: "Balanced" },
    }
  };

  // ==================== LINEAR ALGEBRA HELPERS ====================
  function invertMatrix(M, ridge = 0) {
    const n = M.length;
    const A = M.map((row, i) => [...row.map((v, j) => (i === j ? v + ridge : v)), ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
    for (let col = 0; col < n; col++) {
      let piv = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
      }
      [A[col], A[piv]] = [A[piv], A[col]];
      if (Math.abs(A[col][col]) < 1e-12) {
        if (ridge < 1e-3) return invertMatrix(M, ridge === 0 ? 1e-6 : ridge * 100);
        return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 / Math.max(Math.abs(M[i][i]), 1e-4) : 0)));
      }
      const diag = A[col][col];
      for (let j = 0; j < 2 * n; j++) A[col][j] /= diag;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = A[r][col];
        for (let j = 0; j < 2 * n; j++) A[r][j] -= f * A[col][j];
      }
    }
    return A.map(row => row.slice(n));
  }

  function solveLinear(A, b, ridge = 0) {
    const n = b.length;
    const M = A.map((row, i) => [...row.map((v, j) => (i === j ? v + ridge : v)), b[i]]);
    for (let col = 0; col < n; col++) {
      let piv = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      }
      [M[col], M[piv]] = [M[piv], M[col]];
      if (Math.abs(M[col][col]) < 1e-12) {
        if (ridge < 1e-3) return solveLinear(A, b, ridge === 0 ? 1e-6 : ridge * 100);
        return b.map((v, i) => v / Math.max(Math.abs(A[i][i]), 1e-4));
      }
      const diag = M[col][col];
      for (let j = col; j <= n; j++) M[col][j] /= diag;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = M[r][col];
        for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
      }
    }
    return M.map(row => row[n]);
  }

  function expit(z) {
    if (z >= 0) { const ez = Math.exp(-z); return 1 / (1 + ez); }
    const ez = Math.exp(z); return ez / (1 + ez);
  }

  function grmProbsDerivs(etaLin, a, thresholds) {
    const ps = [1], dp = [0], d2p = [0];
    for (let k = 0; k < 4; k++) {
      const p = expit(etaLin - a * thresholds[k]);
      const d1 = p * (1 - p);
      const d2 = d1 * (1 - 2 * p);
      ps.push(p); dp.push(d1); d2p.push(d2);
    }
    ps.push(0); dp.push(0); d2p.push(0);
    const probs = new Array(5), dLogp = new Array(5), d2Logp = new Array(5);
    for (let y = 0; y < 5; y++) {
      const pr = Math.max(1e-12, Math.min(1, ps[y] - ps[y + 1]));
      const dpr = dp[y] - dp[y + 1];
      const d2pr = d2p[y] - d2p[y + 1];
      probs[y] = pr;
      dLogp[y] = dpr / pr;
      d2Logp[y] = (d2pr * pr - dpr * dpr) / (pr * pr);
    }
    return { probs, dLogp, d2Logp };
  }

  function resolvePrior(countryIso2) {
    const c = (countryIso2 || "").toUpperCase();
    const reg = DATA.priors.iso2_to_region[c];
    if (reg && DATA.priors.regions[reg]) {
      return { mat: DATA.priors.regions[reg].mat, region: reg, source: "Regional Disattenuated PSD" };
    }
    return { mat: DATA.priors.global, region: reg || "Global", source: "Global Pooled PSD" };
  }

  // ==================== 7D MULTIVARIATE MAP RI-GRM ====================
  function extractCoreObs(responses) {
    const obs = [];
    const counts = { C1: 0, C2: 0, C3: 0, C4: 0, C5: 0, C6: 0 };
    let offscale = 0;
    for (const [iid, val] of Object.entries(responses)) {
      const it = ITEMS_BY_ID[iid];
      if (!it || (it.tier !== "Tier 1 Core" && it.tier !== "Tier 1 Pilot Reserve")) continue;
      if (val == null || typeof val === "boolean") continue;
      const iv = Number(val);
      if (OFFSCALE.has(iv)) { offscale++; continue; }
      if (!Number.isInteger(iv) || iv < 1 || iv > 5) continue;
      const yRec = it.pol === 1 ? (iv - 1) : (5 - iv);
      const sJ = it.type === "bipolar_agree_5pt" ? it.pol : 0;
      obs.push({ id: iid, dim: it.dim, dIdx: DIM_IDX[it.dim], pol: it.pol, yRaw: iv, yRec, sJ, a: it.a, b: it.b });
      counts[it.dim]++;
    }
    return { obs, counts, offscale };
  }

  function fit7DMap(obs, sigmaR, sigmaEta = 0.65) {
    const P0 = Array.from({ length: 7 }, () => new Array(7).fill(0));
    const invS = invertMatrix(sigmaR);
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) P0[i][j] = invS[i][j];
    P0[6][6] = 1 / (sigmaEta * sigmaEta);

    const x = new Array(7).fill(0);
    if (obs.length === 0) {
      const cov0 = invertMatrix(P0);
      return { x, se: cov0.map((r, i) => Math.sqrt(Math.max(r[i], 1e-9))), cov: cov0 };
    }

    function evalObjGradHess(xv) {
      let obj = 0;
      const grad = new Array(7).fill(0);
      const H = P0.map(r => [...r]);
      for (let i = 0; i < 7; i++) {
        let p0x = 0;
        for (let j = 0; j < 7; j++) p0x += P0[i][j] * xv[j];
        obj += 0.5 * xv[i] * p0x;
        grad[i] += p0x;
      }
      for (const ob of obs) {
        const etaLin = ob.a * xv[ob.dIdx] + ob.sJ * xv[6];
        const { probs, dLogp, d2Logp } = grmProbsDerivs(etaLin, ob.a, ob.b);
        const y = ob.yRec;
        obj -= Math.log(probs[y]);
        const dl = dLogp[y];
        const w = Math.max(-d2Logp[y], 1e-6);
        grad[ob.dIdx] -= ob.a * dl;
        if (ob.sJ !== 0) grad[6] -= ob.sJ * dl;
        H[ob.dIdx][ob.dIdx] += w * ob.a * ob.a;
        if (ob.sJ !== 0) {
          H[ob.dIdx][6] += w * ob.a * ob.sJ;
          H[6][ob.dIdx] += w * ob.a * ob.sJ;
          H[6][6] += w * ob.sJ * ob.sJ;
        }
      }
      return { obj, grad, H };
    }

    for (let iter = 0; iter < 35; iter++) {
      const { obj, grad, H } = evalObjGradHess(x);
      for (let i = 0; i < 7; i++) H[i][i] += 1e-6;
      const step = solveLinear(H, grad);
      let alpha = 1.0, improved = false;
      for (let ls = 0; ls < 12; ls++) {
        const cand = x.map((v, i) => Math.max(-3.5, Math.min(3.5, v - alpha * step[i])));
        if (evalObjGradHess(cand).obj <= obj + 1e-10) {
          let maxDiff = 0;
          for (let i = 0; i < 7; i++) { maxDiff = Math.max(maxDiff, Math.abs(cand[i] - x[i])); x[i] = cand[i]; }
          improved = true;
          if (maxDiff < 1e-6) iter = 999;
          break;
        }
        alpha *= 0.5;
      }
      if (!improved) break;
    }

    const finalH = evalObjGradHess(x).H;
    for (let i = 0; i < 7; i++) finalH[i][i] += 1e-6;
    const cov = invertMatrix(finalH);
    const se = cov.map((r, i) => Math.sqrt(Math.max(r[i], 1e-9)));
    return { x, se, cov };
  }

  // ==================== ONLINE MULTIVARIATE 6D A-OPTIMAL CAT ====================
  function selectNextCatItem(administeredSet, xHat, covPost, dimAdminCounts = null, skippedSet = null) {
    let best = null, bestScore = -1;
    let minCount = Infinity;
    if (dimAdminCounts) {
      for (let d = 0; d < 6; d++) if (dimAdminCounts[d] < minCount) minCount = dimAdminCounts[d];
    }
    for (const it of DATA.items) {
      if (it.tier !== "Tier 1 Core" && it.tier !== "Tier 1 Pilot Reserve") continue;
      if (administeredSet.has(it.id)) continue;
      if (skippedSet && skippedSet.has(it.id)) continue;
      const dIdx = DIM_IDX[it.dim];
      const sJ = it.type === "bipolar_agree_5pt" ? it.pol : 0;
      const etaLin = it.a * xHat[dIdx] + sJ * xHat[6];
      const { probs, dLogp } = grmProbsDerivs(etaLin, it.a, it.b);
      let infoScalar = 0;
      for (let k = 0; k < 5; k++) infoScalar += probs[k] * dLogp[k] * dLogp[k];
      if (infoScalar < 1e-9) continue;

      let num = 0;
      for (let r = 0; r < 6; r++) {
        const cg = covPost[r][dIdx] * it.a + covPost[r][6] * sJ;
        num += cg * cg;
      }
      const gCg = it.a * it.a * covPost[dIdx][dIdx] + 2 * it.a * sJ * covPost[dIdx][6] + sJ * sJ * covPost[6][6];
      let traceDrop = num / (1 / infoScalar + gCg);
      // Prevent axis starvation when respondents skip multiple questions
      if (dimAdminCounts && dimAdminCounts[dIdx] > minCount + 1) {
        traceDrop /= (1 + 0.35 * (dimAdminCounts[dIdx] - minCount - 1));
      }
      if (traceDrop > bestScore) { bestScore = traceDrop; best = it; }
    }
    return best;
  }

  // ==================== PERSON-FIT (7D l_z*) & CHRONOLOGICAL ANTI-GAMING ====================
  function computeHygiene(obs, xHat, offscaleCount, adminOrder = null, covPost = null, itemLatencies = null) {
    const nObs = obs.length;
    if (nObs === 0) {
      return { status: "INSUFFICIENT_DATA", lzStar: null, lzDrasgow: null, longstring: 0, midLongstring: 0, midRate: 0, cyclicRatio: 0, medianLatencyMs: null, altRatio: 0, oscRatio: 0, oddEvenR: null, withinMad: null, antonymMismatch: null, offscaleRate: offscaleCount > 0 ? 1 : 0, flags: ["INSUFFICIENT_CORE_ITEMS"] };
    }
    // 7D person-fit including 7th acquiescence trait eta_acq + finite-sample MAP df_eff/2 centering
    const Iobs = Array.from({ length: 7 }, () => Array(7).fill(0));
    const dimCov = [0, 0, 0, 0, 0, 0, 0];
    const dimInfo = [0, 0, 0, 0, 0, 0, 0];
    const cache = [];
    let lObs = 0, eTot = 0, vDrasgow = 0;
    for (const ob of obs) {
      const etaLin = ob.a * xHat[ob.dIdx] + ob.sJ * xHat[6];
      const { probs, dLogp } = grmProbsDerivs(etaLin, ob.a, ob.b);
      const logp = probs.map(p => Math.log(p));
      const rTheta = dLogp.map(dl => ob.a * dl);
      const rAcq = dLogp.map(dl => ob.sJ * dl);
      let ei = 0, vi = 0, covTh = 0, infoTh = 0, covAcq = 0, infoAcq = 0, infoCross = 0;
      for (let k = 0; k < 5; k++) ei += probs[k] * logp[k];
      for (let k = 0; k < 5; k++) {
        const c = logp[k] - ei;
        vi += probs[k] * c * c;
        covTh += probs[k] * c * rTheta[k];
        infoTh += probs[k] * rTheta[k] * rTheta[k];
        covAcq += probs[k] * c * rAcq[k];
        infoAcq += probs[k] * rAcq[k] * rAcq[k];
        infoCross += probs[k] * rTheta[k] * rAcq[k];
      }
      Iobs[ob.dIdx][ob.dIdx] += infoTh;
      Iobs[6][6] += infoAcq;
      Iobs[ob.dIdx][6] += infoCross;
      Iobs[6][ob.dIdx] += infoCross;
      lObs += logp[ob.yRec];
      eTot += ei;
      vDrasgow += vi;
      dimCov[ob.dIdx] += covTh;
      dimInfo[ob.dIdx] += infoTh;
      dimCov[6] += covAcq;
      dimInfo[6] += infoAcq;
      cache.push({ dIdx: ob.dIdx, probs, logp, rTheta, rAcq, ei });
    }
    const cD = new Array(7).fill(0);
    if (covPost && covPost.length === 7) {
      for (let i = 0; i < 7; i++) {
        let acc = 0;
        for (let j = 0; j < 7; j++) acc += covPost[i][j] * dimCov[j];
        cD[i] = acc;
      }
    } else {
      for (let d = 0; d < 7; d++) cD[d] = dimInfo[d] > 1e-8 ? dimCov[d] / dimInfo[d] : 0;
    }
    let tau2 = 0;
    for (const item of cache) {
      const cd = cD[item.dIdx];
      const ca = cD[6];
      for (let k = 0; k < 5; k++) {
        const adj = (item.logp[k] - item.ei) - cd * item.rTheta[k] - ca * item.rAcq[k];
        tau2 += item.probs[k] * adj * adj;
      }
    }
    let dfEff = 0;
    if (covPost) {
      for (let i = 0; i < 7; i++) for (let j = 0; j < 7; j++) dfEff += Iobs[i][j] * covPost[j][i];
    }
    const lzStar = (lObs - eTot - 0.5 * dfEff) / Math.sqrt(Math.max(tau2, 1e-8));
    const lzDrasgow = (lObs - eTot - 0.5 * dfEff) / Math.sqrt(Math.max(vDrasgow, 1e-8));

    // Preserve TRUE chronological administration order (never sort alphabetically by item ID)
    let orderedObs = [...obs];
    if (Array.isArray(adminOrder) && adminOrder.length > 0) {
      const rankMap = new Map(adminOrder.map((id, idx) => [id, idx]));
      orderedObs.sort((a, b) => {
        const ra = rankMap.has(a.id) ? rankMap.get(a.id) : 1e9;
        const rb = rankMap.has(b.id) ? rankMap.get(b.id) : 1e9;
        return ra - rb;
      });
    }
    const raw = orderedObs.map(o => o.yRaw);
    // Track non-midpoint straightlining (>=12 consecutive OR >=85% single non-midpoint category over >=18 items) AND midpoint straightlining
    let longstring = 0, cur = 0, midLongstring = 0, curMid = 0, midCount = 0;
    const nonMidCounts = { 1: 0, 2: 0, 4: 0, 5: 0 };
    for (let i = 0; i < raw.length; i++) {
      if (raw[i] === 3) {
        midCount++;
        curMid++;
        if (curMid > midLongstring) midLongstring = curMid;
        cur = 0;
        continue;
      }
      if (nonMidCounts[raw[i]] !== undefined) nonMidCounts[raw[i]]++;
      curMid = 0;
      if (i > 0 && raw[i] === raw[i - 1]) { cur++; } else { cur = 1; }
      if (cur > longstring) longstring = cur;
    }
    const midRate = raw.length > 0 ? midCount / raw.length : 0;
    const nonMidMaxRate = raw.length > 0 ? Math.max(nonMidCounts[1], nonMidCounts[2], nonMidCounts[4], nonMidCounts[5]) / raw.length : 0;
    let altRatio = 0, oscRatio = 0, meanStep = 0, cyclicRatio = 0;
    if (raw.length >= 2) {
      let flips = 0, osc = 0, steps = 0, cycAsc = 0, cycDesc = 0;
      for (let i = 1; i < raw.length; i++) {
        const diff = Math.abs(raw[i] - raw[i - 1]);
        steps += diff;
        if (diff >= 3) flips++;
        if ((raw[i] - raw[i - 1] === 1) || (raw[i - 1] === 5 && raw[i] === 1)) cycAsc++;
        if ((raw[i - 1] - raw[i] === 1) || (raw[i - 1] === 1 && raw[i] === 5)) cycDesc++;
      }
      for (let i = 2; i < raw.length; i++) {
        if (raw[i] === raw[i - 2] && raw[i] !== raw[i - 1]) osc++;
      }
      altRatio = flips / (raw.length - 1);
      oscRatio = osc / Math.max(raw.length - 2, 1);
      meanStep = steps / (raw.length - 1);
      cyclicRatio = Math.max(cycAsc, cycDesc) / (raw.length - 1);
    }
    // Strictly in-memory response-time speeding check (zero storage, zero telemetry)
    let medianLatencyMs = null;
    if (itemLatencies && typeof itemLatencies === "object") {
      const lats = orderedObs
        .map(o => itemLatencies[o.id])
        .filter(v => typeof v === "number" && Number.isFinite(v) && v >= 0)
        .sort((a, b) => a - b);
      if (lats.length >= 12) {
        const mid = Math.floor(lats.length / 2);
        medianLatencyMs = lats.length % 2 === 1 ? lats[mid] : (lats[mid - 1] + lats[mid]) / 2;
      }
    }

    // Within-axis split-half agreement (immune to Honest Centrist zero-variance collapse)
    const diffs = [];
    const evenMeans = [];
    const oddMeans = [];
    const withinHalfGaps = [];
    for (const d of CORE_DIMS) {
      const dObs = orderedObs.filter(o => o.dim === d);
      if (dObs.length >= 4) {
        const ev = dObs.filter((_, idx) => idx % 2 === 0).map(o => o.yRec);
        const od = dObs.filter((_, idx) => idx % 2 === 1).map(o => o.yRec);
        const mEv = ev.reduce((s, v) => s + v, 0) / ev.length;
        const mOd = od.reduce((s, v) => s + v, 0) / od.length;
        evenMeans.push(mEv);
        oddMeans.push(mOd);
        withinHalfGaps.push(Math.abs(mEv - mOd));
      }
      const fwd = dObs.filter(o => o.pol === 1).map(o => o.yRec);
      const rev = dObs.filter(o => o.pol === -1).map(o => o.yRec);
      if (fwd.length >= 2 && rev.length >= 2) {
        const mf = fwd.reduce((s, v) => s + v, 0) / fwd.length;
        const mr = rev.reduce((s, v) => s + v, 0) / rev.length;
        diffs.push(Math.abs(mf - mr));
      }
    }
    const withinMad = withinHalfGaps.length ? withinHalfGaps.reduce((s, v) => s + v, 0) / withinHalfGaps.length : null;
    let oddEvenR = null;
    let oddEvenEligible = false;
    if (evenMeans.length >= 3) {
      const nPairs = evenMeans.length;
      const mE = evenMeans.reduce((s, v) => s + v, 0) / nPairs;
      const mO = oddMeans.reduce((s, v) => s + v, 0) / nPairs;
      let cov = 0, varE = 0, varO = 0;
      for (let i = 0; i < nPairs; i++) {
        const de = evenMeans[i] - mE;
        const do_ = oddMeans[i] - mO;
        cov += de * do_;
        varE += de * de;
        varO += do_ * do_;
      }
      const stdE = Math.sqrt(varE / nPairs);
      const stdO = Math.sqrt(varO / nPairs);
      if (stdE > 1e-6 && stdO > 1e-6) oddEvenR = cov / Math.sqrt(varE * varO);
      // Only apply between-axis Pearson r when respondent has genuine between-axis spread
      oddEvenEligible = (stdE >= 0.80 && stdO >= 0.80);
    }
    const antonymMismatch = diffs.length ? diffs.reduce((s, v) => s + v, 0) / diffs.length : null;
    const offscaleRate = offscaleCount / Math.max(nObs + offscaleCount, 1);
    const flags = [];
    if (lzStar < -1.40) flags.push("LOW_PERSON_FIT_LZ_STAR");
    if (longstring >= 12 || (raw.length >= 18 && nonMidMaxRate >= 0.85)) flags.push("STRAIGHTLINING_LONGSTRING");
    if (midLongstring >= 12 || (raw.length >= 18 && midRate >= 0.85)) flags.push("MIDPOINT_STRAIGHTLINING");
    if ((altRatio >= 0.65 && oscRatio >= 0.65) || altRatio >= 0.75 || (oscRatio >= 0.85 && meanStep >= 1.5 && raw.length >= 12) || (oscRatio >= 0.88 && raw.length >= 16)) {
      flags.push("ALTERNATING_GAMING_PATTERN");
    }
    if (raw.length >= 15 && cyclicRatio >= 0.80) flags.push("CYCLIC_PATTERN_GAMING");
    if (nObs >= 12 && Math.abs(xHat[6]) >= 2.0) flags.push("EXTREME_ACQUIESCENCE");
    if (nObs >= 30 && ((withinMad !== null && withinMad >= 1.75) || (oddEvenEligible && oddEvenR !== null && oddEvenR < 0.20))) {
      flags.push("LOW_ODD_EVEN_CONSISTENCY");
    }
    if (antonymMismatch !== null && antonymMismatch >= 2.2) flags.push("SEVERE_ANTONYM_CONTRADICTION");
    if (offscaleRate > 0.30) flags.push("HIGH_OFFSCALE_MISSINGNESS");
    if (medianLatencyMs !== null && medianLatencyMs < 700) flags.push("RAPID_SPEEDING_PATTERN");

    let status = "CLEAN";
    if (
      flags.includes("ALTERNATING_GAMING_PATTERN") ||
      flags.includes("STRAIGHTLINING_LONGSTRING") ||
      flags.includes("CYCLIC_PATTERN_GAMING") ||
      flags.length >= 2
    ) {
      status = "FLAGGED_INVALID_OR_GAMING";
    } else if (flags.length === 1) {
      status = "CAUTION_REVIEW";
    }
    return { status, lzStar, lzDrasgow, longstring, midLongstring, midRate, cyclicRatio, medianLatencyMs, altRatio, oscRatio, oddEvenR, withinMad, antonymMismatch, offscaleRate, flags };
  }

  // ==================== PARTYMATCHERV3 (FULL-COVARIANCE EIV MAHALANOBIS) ====================

  // ==================== SUPPLEMENTAL EXTENDED PARTY POLES (OPT-IN ONLY) ====================
  // Clearly badged as Supplemental Estimates (never mixed silently with V-Party / CHES empirical rows).
  // Vector order: [C1(-Market/+Redist), C2(-Trad/+Secular), C3(-Exec/+Checks), C4(-Inst/+Populist), C5(-Egal/+Merit), C6(-Growth/+Climate)]
  const SUPPLEMENTAL_PARTIES = {
    IN: [
      { id: "SUP_IN_AAP", p: "AAP", full: "Aam Aadmi Party (Welfare & Anti-Corruption Populist)", c: "IN", r: "East & South Asia", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [0.85, 0.15, 0.25, 1.15, -0.35, 0.10], se: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45] },
      { id: "SUP_IN_CPIM", p: "CPI(M)", full: "Communist Party of India (Marxist)", c: "IN", r: "East & South Asia", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [1.65, 1.10, 0.45, 0.65, -1.25, 0.45], se: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45] },
      { id: "SUP_IN_TMC", p: "TMC", full: "All India Trinamool Congress (West Bengal Stronghold)", c: "IN", r: "East & South Asia", y: 2024, src: "Supplemental Estimate", scope: "Regional", sup: true, v: [0.80, 0.65, -0.10, 0.75, -0.35, 0.15], se: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45] },
      { id: "SUP_IN_DMK", p: "DMK", full: "Dravida Munnetra Kazhagam (Tamil Nadu · Social Justice)", c: "IN", r: "East & South Asia", y: 2024, src: "Supplemental Estimate", scope: "Regional", sup: true, v: [0.95, 1.25, 0.55, 0.25, -1.05, 0.20], se: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45] },
      { id: "SUP_IN_SP", p: "SP", full: "Samajwadi Party (Uttar Pradesh · Social Justice Welfare)", c: "IN", r: "East & South Asia", y: 2024, src: "Supplemental Estimate", scope: "Regional", sup: true, v: [0.90, 0.55, 0.20, 0.45, -0.80, -0.15], se: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45] },
      { id: "SUP_IN_BSP", p: "BSP", full: "Bahujan Samaj Party (Ambedkarite Social Egalitarian)", c: "IN", r: "East & South Asia", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [0.75, 0.40, 0.10, 0.30, -1.15, -0.25], se: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45] },
    ],
    US: [
      { id: "SUP_US_PROG", p: "Prog / DSA", full: "Progressive / Democratic Socialist Wing", c: "US", r: "North America", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [1.35, 1.25, 0.90, 0.70, -1.10, 1.45], se: [0.40, 0.40, 0.40, 0.40, 0.40, 0.40] },
      { id: "SUP_US_LIB", p: "Libertarian", full: "Libertarian Party (Free-Market Civil Libertarian)", c: "US", r: "North America", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [-1.65, 0.60, 1.35, 0.65, -0.15, -1.05], se: [0.40, 0.40, 0.40, 0.40, 0.40, 0.40] },
      { id: "SUP_US_GRN", p: "Green Party", full: "Green Party of the United States", c: "US", r: "North America", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [1.30, 1.30, 1.05, 0.85, -1.05, 1.80], se: [0.40, 0.40, 0.40, 0.40, 0.40, 0.40] },
      { id: "SUP_US_MAGA", p: "MAGA Wing", full: "America First / Nationalist Populist Wing", c: "US", r: "North America", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [-0.85, -1.35, -1.15, 1.35, 1.05, -1.55], se: [0.40, 0.40, 0.40, 0.40, 0.40, 0.40] },
    ],
    ZA: [
      { id: "SUP_ZA_MK", p: "MK Party", full: "uMkhonto weSizwe (Populist Nationalist Left)", c: "ZA", r: "Sub-Saharan Africa", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [1.10, -0.75, -0.95, 1.35, 0.20, -0.75], se: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45] },
      { id: "SUP_ZA_IFP", p: "IFP", full: "Inkatha Freedom Party (Traditional Market Conservative)", c: "ZA", r: "Sub-Saharan Africa", y: 2024, src: "Supplemental Estimate", scope: "Regional", sup: true, v: [-0.65, -0.85, 0.15, -0.10, 0.65, -0.50], se: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45] },
    ],
    AU: [
      { id: "SUP_AU_ON", p: "One Nation", full: "Pauline Hanson's One Nation (Nationalist Populist)", c: "AU", r: "Oceania", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [-0.45, -1.25, -0.85, 1.35, 0.95, -1.45], se: [0.40, 0.40, 0.40, 0.40, 0.40, 0.40] },
      { id: "SUP_AU_TEAL", p: "Teal Ind.", full: "Teal Independents (Market-Liberal Climate & Integrity)", c: "AU", r: "Oceania", y: 2024, src: "Supplemental Estimate", scope: "National", sup: true, v: [-0.75, 0.95, 1.15, -0.55, -0.50, 1.45], se: [0.40, 0.40, 0.40, 0.40, 0.40, 0.40] },
    ],
  };

  function resolveWeights6(weightsOrSalience) {
    if (Array.isArray(weightsOrSalience) && weightsOrSalience.length === 6 && typeof weightsOrSalience[0] === "number") {
      return weightsOrSalience.map(v => Math.max(0.25, Math.min(3.0, Number(v) || 1.0)));
    }
    const salSet = new Set(Array.isArray(weightsOrSalience) ? weightsOrSalience : []);
    return CORE_DIMS.map(d => (salSet.has(d) ? 1.5 : 1.0));
  }

  function explainPartyMatch(theta6, partyVec, excludeC6 = false, se6 = null, partySe = null, weights6 = null) {
    const tr = t();
    const W = resolveWeights6(weights6);
    const dims = excludeC6 ? CORE_DIMS.slice(0, 5) : CORE_DIMS;
    const wMean = dims.reduce((s, _, i) => s + W[i], 0) / dims.length;
    const diffs = dims.map((d, i) => {
      const u = theta6[i], p = partyVec[i], rawGap = Math.abs(u - p);
      const vTot = (se6 ? se6[i] * se6[i] : 0.20) + (partySe ? partySe[i] * partySe[i] : 0.09);
      const wNorm = W[i] / Math.max(wMean, 1e-6);
      const contrib = (wNorm * rawGap * rawGap) / Math.max(vTot, 1e-6);
      const dl = tr.dims[d];
      const sharedPole = (u + p) >= 0 ? dl.right : dl.left;
      const userDir = u > p ? dl.right : dl.left;
      return { d, name: dl.name, gap: rawGap, contrib, sharedPole, userDir };
    });
    const byClose = [...diffs].sort((a, b) => a.contrib - b.contrib);
    const biggest = byClose[byClose.length - 1];
    return {
      agreements: byClose.slice(0, 2),
      biggestGap: biggest,
    };
  }

  function matchParties(theta6, se6, countryIso2, salienceOrWeights, topK = 5, includeSupplemental = false, scopeFilter = 'ALL', covPost6 = null) {
    const iso = (countryIso2 || "").toUpperCase();
    let cands = [...(PARTIES_BY_COUNTRY[iso] || [])];
    if (includeSupplemental && SUPPLEMENTAL_PARTIES[iso]) {
      let sups = SUPPLEMENTAL_PARTIES[iso];
      if (scopeFilter && scopeFilter !== "ALL") {
        sups = sups.filter(s => s.scope === scopeFilter);
      }
      cands = [...cands, ...sups];
    }
    const baseW = resolveWeights6(salienceOrWeights);
    const tauM = 2.15, z90 = 1.64485;

    const scored = cands.map(p => {
      // Properly handle c6p: true 5-axis parties by dropping axis 5
      const activeIdx = p.c6p ? [0, 1, 2, 3, 4] : [0, 1, 2, 3, 4, 5];
      const m = activeIdx.length;
      const wMean = activeIdx.reduce((s, i) => s + baseW[i], 0) / m;
      const wNorm = activeIdx.map(i => baseW[i] / Math.max(wMean, 1e-6));
      const sqrtW = wNorm.map(w => Math.sqrt(w));
      const delta = activeIdx.map(i => theta6[i] - p.v[i]);

      // Combined covariance Sigma_tot = Sigma_theta + Sigma_p
      const sigTot = Array.from({ length: m }, (_, a) =>
        Array.from({ length: m }, (_, b) => {
          const ia = activeIdx[a], ib = activeIdx[b];
          const covVal = covPost6 ? covPost6[ia][ib] : (ia === ib ? se6[ia] * se6[ia] : 0);
          return covVal + (ia === ib ? p.se[ia] * p.se[ia] : 0);
        })
      );
      const invSig = invertMatrix(sigTot, 1e-6);

      // Weighted Mahalanobis distance: d_W^2 = (theta - p)^T W^{1/2} (Sigma_theta + Sigma_p)^{-1} W^{1/2} (theta - p)
      const z = delta.map((d, a) => sqrtW[a] * d);
      const v = new Array(m).fill(0);
      for (let a = 0; a < m; a++) {
        let sum = 0;
        for (let b = 0; b < m; b++) sum += invSig[a][b] * z[b];
        v[a] = sum;
      }
      let d2 = 0;
      for (let a = 0; a < m; a++) d2 += z[a] * v[a];
      d2 = Math.max(0, d2);
      const dW = Math.sqrt(d2);

      // Exact quadratic-form variance for 90% CI: A = W^{1/2} invSig W^{1/2}, M = A sigTot
      const u = v.map((val, a) => sqrtW[a] * val);
      let quadTerm = 0;
      for (let a = 0; a < m; a++) {
        for (let b = 0; b < m; b++) quadTerm += u[a] * sigTot[a][b] * u[b];
      }
      const Mmat = Array.from({ length: m }, (_, a) =>
        Array.from({ length: m }, (_, b) => {
          let s = 0;
          for (let c = 0; c < m; c++) s += sqrtW[a] * invSig[a][c] * sqrtW[c] * sigTot[c][b];
          return s;
        })
      );
      let traceTerm = 0;
      for (let a = 0; a < m; a++) {
        for (let b = 0; b < m; b++) traceTerm += Mmat[a][b] * Mmat[b][a];
      }
      const varD2 = 4 * quadTerm + 2 * traceTerm;
      const d2PerDim = d2 / m;
      const seD2PerDim = Math.sqrt(Math.max(varD2, 1e-12)) / m;
      const denom = 2 * tauM * tauM;
      const matchPct = 100 * Math.exp(-d2PerDim / denom);
      const lo90 = 100 * Math.exp(-Math.max(0, d2PerDim + z90 * seD2PerDim) / denom);
      const hi90 = 100 * Math.exp(-Math.max(0, d2PerDim - z90 * seD2PerDim) / denom);
      return {
        ...p,
        dW: Number(dW.toFixed(3)),
        matchPct: Number(matchPct.toFixed(2)),
        lo90: Number(lo90.toFixed(2)),
        hi90: Number(hi90.toFixed(2)),
      };
    });
    scored.sort((a, b) => b.matchPct - a.matchPct);
    return scored.slice(0, topK);
  }

  // ==================== TIER-3 SCORING ====================
  function scoreTier3(responses) {
    const rawScreen = responses["M1-SCREEN"];
    const m1Screen = (rawScreen != null && typeof rawScreen !== "boolean") ? Number(rawScreen) : null;
    let m1 = { status: "NOT_ADMINISTERED" };
    if (m1Screen === 2 || m1Screen === 98 || m1Screen === 99) {
      m1 = { status: "EXEMPT_NON_PARTISAN", m1Screen };
    } else {
      const m1Items = TIER3_BY_DIM["M1"] || [];
      const fwd = [], rev = [];
      for (const it of m1Items) {
        const rawV = responses[it.id];
        if (it.type !== "warmth_bar_0_10_segmented" || rawV == null || typeof rawV === "boolean" || (typeof rawV === "string" && rawV.trim() === "")) continue;
        const numV = Number(rawV);
        const OFFSCALE_WARMTH = new Set([98, 99, -1, 88, 999]);
        if (!Number.isFinite(numV) || OFFSCALE_WARMTH.has(numV) || numV < 0 || numV > 10) continue;
        if (it.pol === 1) fwd.push(numV);
        else rev.push(numV);
      }
      if (fwd.length && rev.length) {
        const mf = fwd.reduce((a, b) => a + b, 0) / fwd.length;
        const mr = rev.reduce((a, b) => a + b, 0) / rev.length;
        m1 = { status: "SCORED", inParty: Number(mf.toFixed(2)), outParty: Number(mr.toFixed(2)), gap: Number((mf - mr).toFixed(2)) };
      }
    }
    const m5Items = TIER3_BY_DIM["M5"] || [];
    const m5Scores = [];
    for (const it of m5Items) {
      const rawV = responses[it.id];
      if (rawV == null || typeof rawV === "boolean") continue;
      const numV = Number(rawV);
      if (!Number.isInteger(numV) || OFFSCALE.has(numV) || numV < 1 || numV > 5) continue;
      const yRec = it.pol === 1 ? (numV - 1) : (5 - numV);
      m5Scores.push({ id: it.id, high: it.high, score: yRec * 25 });
    }
    const scoreBipolarModule = (dimCode) => {
      const items = TIER3_BY_DIM[dimCode] || [];
      const vals = [];
      for (const it of items) {
        const rawV = responses[it.id];
        if (rawV == null || typeof rawV === "boolean") continue;
        const numV = Number(rawV);
        if (!Number.isInteger(numV) || OFFSCALE.has(numV) || numV < 1 || numV > 5) continue;
        const yRec = it.pol === 1 ? (numV - 1) : (5 - numV);
        vals.push(yRec * 25);
      }
      if (!vals.length) return null;
      return { pct: Math.round(vals.reduce((a, b) => a + b, 0) / vals.length), n: vals.length };
    };
    const m6 = scoreBipolarModule("M6");
    const m7 = scoreBipolarModule("M7");
    return { m1, m5: m5Scores, m6, m7 };
  }

  // ==================== APPLICATION STATE ====================
  const state = {
    lang: "en",
    view: "setup",
    country: "US",
    targetLen: 36,
    adaptiveMode: false,
    includeTier3: false,
    queue: [],
    cursor: 0,
    responses: {},
    skippedSet: new Set(),
    skippedCount: 0,
    poolExhausted: false,
    lastShownItemId: null,
    itemShownAt: 0,
    itemLatencies: {},
    salience: [],
    salienceWeights: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    percentileRegion: "AUTO",
    lastReport: null,
    compareCountry: "US",
    extendedView: false,
    extendedScope: "ALL",
    globalRegion: "ALL",
    globalSearch: "",
    friendProfile: null,
    shortcutsEnabled: true,
    viewingShared: false,
    answerOrder: [],
    showFlaggedMatches: false,
    _advTimer: null,
  };

  const AXIS_THEMES = {
    C1: { leftColor: "#BE123C", rightColor: "#0369A1" },
    C2: { leftColor: "#6D28D9", rightColor: "#B45309" },
    C3: { leftColor: "#0F766E", rightColor: "#475569" },
    C4: { leftColor: "#1D4ED8", rightColor: "#C2410C" },
    C5: { leftColor: "#57534E", rightColor: "#15803D" },
    C6: { leftColor: "#4338CA", rightColor: "#B91C1C" },
  };

  const ARCHETYPES = [
    { name: "Green Pluralist", vec: [1.0, 1.3, 1.2, -0.3, -0.7, 1.6], blurb: "You prioritize rapid climate action, secular pluralism, strong democratic safeguards, and egalitarian fairness." },
    { name: "Social Democrat", vec: [1.2, 0.9, 0.9, -0.6, -0.5, 0.9], blurb: "You favor universal public provision and economic redistribution within an institutional, rule-of-law democracy." },
    { name: "Left Populist", vec: [1.4, 0.8, 0.4, 1.2, -0.6, 0.8], blurb: "You champion working-class redistribution and challenge entrenched elites, favoring direct popular sovereignty over technocrats." },
    { name: "Authoritarian State Socialist", vec: [1.4, -0.9, -1.4, -0.5, 0.6, -0.9], blurb: "You pair strong state-led economic redistribution with centralized executive authority, social order, and growth-first priorities." },
    { name: "Traditional Nationalist", vec: [-0.9, -1.2, -0.9, 0.4, 0.9, -1.2], blurb: "You value cultural heritage, decisive executive leadership, social order, and domestic growth over green mandates." },
    { name: "Market Liberal", vec: [-1.3, 0.6, 1.2, -0.7, -0.7, -0.5], blurb: "You combine competitive free markets with strong civil liberties, constitutional checks, and institutional stability." },
    { name: "Green Market Liberal", vec: [-1.1, 0.9, 1.1, -0.6, -0.5, 1.3], blurb: "You combine pro-market innovation and civil liberties with ambitious climate action and institutional accountability." },
    { name: "Right-Libertarian Populist", vec: [-1.4, 0.3, 0.9, 1.2, 0.2, -1.2], blurb: "You champion free markets, individual liberty, and anti-establishment skepticism of regulatory institutions and climate mandates." },
    { name: "Nationalist Populist", vec: [-0.8, -1.2, -1.2, 1.3, 1.0, -1.4], blurb: "You pair traditional cultural identity and growth-first pragmatism with strong anti-establishment populism." },
    { name: "Civic Nationalist", vec: [-0.3, -0.8, 0.5, 0.3, 0.3, -0.6], blurb: "You combine national identity and cultural continuity with constitutional checks and pragmatic economic policy." },
    { name: "Civic Centrist", vec: [0.2, 0.7, 0.8, -0.8, -0.3, 0.4], blurb: "You favor steady expert institutions, constitutional checks, secular inclusion, and balanced economic pragmatism." },
    { name: "Conservative Pragmatist", vec: [-0.8, -0.4, 0.4, -0.8, 0.4, -0.4], blurb: "You support pro-market fiscal restraint, institutional stability, and gradual reform anchored in tradition." },
    { name: "Communitarian Traditionalist", vec: [0.7, -1.0, -0.4, 0.5, 0.5, -0.4], blurb: "You combine economic solidarity and public safety nets with traditional social cohesion and community order." },
    { name: "Eco-Populist", vec: [1.0, 0.7, 0.3, 1.1, -0.6, 1.5], blurb: "You combine urgent ecological transformation with grassroots skepticism of corporate and political establishments." },
    { name: "Technocratic Reformer", vec: [-0.4, 0.4, 0.7, -1.3, -0.2, 0.3], blurb: "You trust evidence-based policy, independent experts, and balanced market-and-state compromises." },
    { name: "Anti-Establishment Maverick", vec: [0.0, -0.2, -0.5, 1.5, 0.3, -0.3], blurb: "You are deeply skeptical of entrenched elites and institutions, prioritizing direct popular accountability." },
  ];

  const FEATURED_GLOBAL_COUNTRIES = [
    "IN", "US", "GB", "DE", "FR", "BR", "JP", "CA", "AU", "ES", "IT", "SE",
    "NL", "PL", "ZA", "MX", "KR", "ID", "TR", "IL", "AR", "NZ", "NO", "GR"
  ];

  function t() { return I18N[state.lang] || I18N.en; }

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.add("hidden"), 3200);
  }

  function cholesky6(M) {
    const L = Array.from({ length: 6 }, () => new Float64Array(6));
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = M[i][j];
        for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
        if (i === j) {
          L[i][j] = Math.sqrt(Math.max(sum, 1e-6));
        } else {
          L[i][j] = sum / L[j][j];
        }
      }
    }
    return L;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function() {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function classifyArchetype(theta6, cov6 = null, weights = null) {
    const tr = t();
    const shares = DATA.archetype_shares || null;
    const W = resolveWeights6(weights);
    const wMean = W.reduce((s, v) => s + v, 0) / 6;
    const wNorm = W.map(v => v / Math.max(wMean, 1e-6));
    const sqrtW = wNorm.map(v => Math.sqrt(v));

    const isBalancedVec = (vec) => {
      let sumSq = 0, maxA = 0;
      for (let i = 0; i < 6; i++) {
        const wv = sqrtW[i] * Math.abs(vec[i]);
        sumSq += wNorm[i] * vec[i] * vec[i];
        if (wv > maxA) maxA = wv;
      }
      return Math.sqrt(sumSq / 6) < 0.45 && maxA < 0.78;
    };
    const pointIsBalanced = isBalancedVec(theta6);

    // Build 6x6 covariance (fallback to diagonal 0.48^2 if absent)
    const covMat = (cov6 && Array.isArray(cov6) && cov6.length === 6)
      ? cov6.map(r => [...r])
      : Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => (i === j ? 0.2304 : 0)));

    // Unified salience-weighted Euclidean distance metric for both MC draws and tie-breaking
    const weightedDistSq = (v, target) => {
      let d2 = 0;
      for (let i = 0; i < 6; i++) {
        const diff = v[i] - target[i];
        d2 += wNorm[i] * diff * diff;
      }
      return d2;
    };
    const pointDist = ARCHETYPES.map(a => weightedDistSq(theta6, a.vec));
    const balPointDist = weightedDistSq(theta6, [0, 0, 0, 0, 0, 0]);

    // Deterministic 200-draw Cholesky Monte Carlo posterior over all 16 archetypes + Balanced Centrist zone
    const L = cholesky6(covMat);
    let seed = 0x70A1C3;
    for (let i = 0; i < 6; i++) seed = (seed * 31 + Math.round((theta6[i] + 5) * 100) + Math.round(W[i] * 100)) >>> 0;
    const rng = mulberry32(seed);
    const N_DRAWS = 200;
    const BAL_IDX = ARCHETYPES.length;
    const counts = new Array(ARCHETYPES.length + 1).fill(0);
    const zStd = new Float64Array(6);
    const draw = new Float64Array(6);
    for (let s = 0; s < N_DRAWS; s++) {
      for (let i = 0; i < 6; i += 2) {
        const u1 = Math.max(1e-12, rng());
        const u2 = rng();
        const r = Math.sqrt(-2 * Math.log(u1));
        const ang = 2 * Math.PI * u2;
        zStd[i] = r * Math.cos(ang);
        zStd[i + 1] = r * Math.sin(ang);
      }
      for (let i = 0; i < 6; i++) {
        let acc = theta6[i];
        for (let j = 0; j <= i; j++) acc += L[i][j] * zStd[j];
        draw[i] = acc;
      }
      if (isBalancedVec(draw)) {
        counts[BAL_IDX]++;
        continue;
      }
      let bestIdx = 0, bestD = Infinity;
      for (let k = 0; k < ARCHETYPES.length; k++) {
        const d2 = weightedDistSq(draw, ARCHETYPES[k].vec);
        if (d2 < bestD) { bestD = d2; bestIdx = k; }
      }
      counts[bestIdx]++;
    }

    const BAL_ARCH = {
      name: "Balanced Centrist",
      isBalanced: true,
      blurb: "Your views sit near the middle across most political dimensions, weighing practical trade-offs case by case rather than following one rigid ideology.",
    };
    const candidates = ARCHETYPES.map((a, k) => ({
      arch: a,
      isBalanced: false,
      prob: counts[k] / N_DRAWS,
      d2: pointDist[k],
    }));
    candidates.push({
      arch: BAL_ARCH,
      isBalanced: true,
      prob: counts[BAL_IDX] / N_DRAWS,
      d2: pointIsBalanced ? -1 : balPointDist,
    });

    const rankedArch = candidates.sort((x, y) => {
      if (Math.abs(y.prob - x.prob) > 1e-9) return y.prob - x.prob;
      return x.d2 - y.d2;
    });

    // If point estimate sits inside the salience-weighted Balanced Centrist zone, keep Balanced Centrist as primary
    // while still reporting its true MC posterior probability and any close hybrid lean.
    let top1 = rankedArch[0];
    let top2 = rankedArch[1];
    if (pointIsBalanced && !top1.isBalanced) {
      const balEntry = rankedArch.find(c => c.isBalanced);
      if (balEntry) {
        top2 = top1;
        top1 = balEntry;
      }
    }

    const hybrid = (top2 && top2.prob > 0 && (top1.prob - top2.prob) <= 0.15)
      ? { name: top2.arch.name, pct: Math.round(top2.prob * 100) }
      : null;

    if (top1.isBalanced) {
      return {
        name: "Balanced Centrist",
        isBalanced: true,
        blurb: BAL_ARCH.blurb,
        hybrid,
        primaryProb: top1.prob,
        empiricalShare: shares ? shares.balanced_centrist_pct : null,
      };
    }

    const rankedDims = CORE_DIMS.map((d, i) => ({ d, v: theta6[i], abs: Math.abs(theta6[i]) })).sort((a, b) => b.abs - a.abs);
    const poleName = (x) => x.v >= 0 ? tr.dims[x.d].right : tr.dims[x.d].left;
    const empShare = shares && shares.pure_global_pct ? shares.pure_global_pct[top1.arch.name] : null;
    return {
      name: top1.arch.name,
      isBalanced: false,
      blurb: `${top1.arch.blurb} Strongest leanings: ${poleName(rankedDims[0])} & ${poleName(rankedDims[1])}.`,
      hybrid,
      primaryProb: top1.prob,
      empiricalShare: typeof empShare === "number" ? empShare : null,
    };
  }

  function computeEmpiricalPercentile(thetaVal, regionKey, dimIdx) {
    const P = DATA.percentiles;
    if (!P || !P.q) return null;
    const reg = P.q[regionKey] ? regionKey : "Global";
    const qsRaw = P.q[reg] && P.q[reg][dimIdx];
    const ps = P.p;
    if (!qsRaw || !ps || qsRaw.length !== ps.length) return null;
    const scale = P.s || 100;
    const qs = qsRaw.map(v => v / scale);
    let pct;
    if (thetaVal < qs[0]) {
      pct = ps[0];
    } else if (thetaVal > qs[qs.length - 1]) {
      pct = ps[ps.length - 1];
    } else {
      pct = 50;
      // Handle exact knot / flat-plateau tie runs [kLo, kHi] via midpoint interpolation
      let tieLo = -1, tieHi = -1;
      for (let k = 0; k < qs.length; k++) {
        if (Math.abs(thetaVal - qs[k]) <= 1e-9) {
          if (tieLo === -1) tieLo = k;
          tieHi = k;
        }
      }
      if (tieLo !== -1) {
        pct = 0.5 * (ps[tieLo] + ps[tieHi]);
      } else {
        for (let k = 0; k < qs.length - 1; k++) {
          if (thetaVal > qs[k] && thetaVal < qs[k + 1]) {
            const span = qs[k + 1] - qs[k];
            const frac = span > 1e-9 ? (thetaVal - qs[k]) / span : 0.5;
            pct = ps[k] + frac * (ps[k + 1] - ps[k]);
            break;
          }
        }
      }
    }
    const clamped = Math.max(1, Math.min(99, Math.round(pct)));
    const cellKey = `${reg}:${CORE_DIMS[dimIdx]}`;
    const isFallback = Array.isArray(P.fb) && P.fb.includes(cellKey);
    return { pct: clamped, region: reg, isFallback };
  }

  function stanceLabel(rightPct, leftName, rightName) {
    const s = t().stances;
    if (rightPct >= 74) return `${s.strongly} ${rightName}`;
    if (rightPct >= 61) return `${s.moderately} ${rightName}`;
    if (rightPct >= 54) return `${s.leaning} ${rightName}`;
    if (rightPct <= 26) return `${s.strongly} ${leftName}`;
    if (rightPct <= 39) return `${s.moderately} ${leftName}`;
    if (rightPct <= 46) return `${s.leaning} ${leftName}`;
    return s.balanced;
  }

  // ==================== NAVIGATION ====================
  function setView(v, opts = {}) {
    clearTimeout(state._advTimer);
    state.view = v;
    for (const name of ["setup", "quiz", "results", "method"]) {
      document.getElementById(`view-${name}`).classList.toggle("hidden", name !== v);
      const btn = document.getElementById(`nav-${name}`);
      if (name === v) {
        btn.className = "nav-pill header-pill rounded-full font-semibold transition-colors bg-ink text-white shrink-0";
        btn.setAttribute("aria-current", "page");
      } else {
        btn.className = "nav-pill header-pill rounded-full font-semibold transition-colors text-stonewarm hover:text-ink hover:bg-stone-200/60 shrink-0";
        btn.removeAttribute("aria-current");
      }
    }
    const hMap = { setup: "hero-title", quiz: "quiz-view-heading", results: "res-archetype-title", method: "method-view-heading" };
    const hEl = document.getElementById(hMap[v]);
    if (hEl && typeof hEl.focus === "function") {
      try { hEl.focus({ preventScroll: true }); } catch (_) { hEl.focus(); }
    }
    if (!opts.fromHistory && typeof history !== "undefined" && typeof history.pushState === "function") {
      const curState = history.state;
      if (!curState || curState.view !== v) {
        try { history.pushState({ view: v }, "", window.location.pathname + window.location.search + (v === "results" ? window.location.hash : "")); } catch (_) {}
      }
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function populateCountries() {
    const codes = Object.keys(PARTIES_BY_COUNTRY).sort((a, b) =>
      (DATA.iso2_names[a] || a).localeCompare(DATA.iso2_names[b] || b)
    );
    const setupSel = document.getElementById("setup-country");
    const resSel = document.getElementById("res-country-switch");
    const optsHtml = codes.map(c => {
      const name = DATA.iso2_names[c] || c;
      return `<option value="${escapeHtml(c)}">${escapeHtml(name)}</option>`;
    }).join("");
    setupSel.innerHTML = optsHtml;
    resSel.innerHTML = optsHtml;
    const defaultCode = detectDefaultCountry();
    state.country = defaultCode;
    state.compareCountry = defaultCode;
    setupSel.value = defaultCode;
    resSel.value = defaultCode;
    updateCountryMeta();
  }

  function detectDefaultCountry() {
    const TZ_TO_ISO2 = {
      "Asia/Kolkata": "IN", "Asia/Calcutta": "IN",
      "Europe/London": "GB", "Europe/Dublin": "IE", "Europe/Paris": "FR",
      "Europe/Berlin": "DE", "Europe/Madrid": "ES", "Europe/Rome": "IT",
      "Europe/Amsterdam": "NL", "Europe/Brussels": "BE", "Europe/Zurich": "CH",
      "Europe/Vienna": "AT", "Europe/Stockholm": "SE", "Europe/Oslo": "NO",
      "Europe/Copenhagen": "DK", "Europe/Helsinki": "FI", "Europe/Warsaw": "PL",
      "Europe/Prague": "CZ", "Europe/Lisbon": "PT", "Europe/Athens": "GR",
      "Europe/Budapest": "HU", "Europe/Bucharest": "RO", "Europe/Kyiv": "UA",
      "Europe/Kiev": "UA", "Europe/Istanbul": "TR", "Europe/Moscow": "RU",
      "America/New_York": "US", "America/Chicago": "US", "America/Denver": "US",
      "America/Los_Angeles": "US", "America/Phoenix": "US", "America/Anchorage": "US",
      "Pacific/Honolulu": "US", "America/Detroit": "US", "America/Indiana/Indianapolis": "US",
      "America/Toronto": "CA", "America/Vancouver": "CA", "America/Edmonton": "CA",
      "America/Halifax": "CA", "America/Winnipeg": "CA", "America/Montreal": "CA",
      "America/Mexico_City": "MX", "America/Monterrey": "MX", "America/Tijuana": "MX",
      "America/Sao_Paulo": "BR", "America/Fortaleza": "BR", "America/Recife": "BR",
      "America/Argentina/Buenos_Aires": "AR", "America/Santiago": "CL",
      "America/Bogota": "CO", "America/Lima": "PE", "America/Caracas": "VE",
      "America/Montevideo": "UY", "America/Costa_Rica": "CR",
      "Asia/Tokyo": "JP", "Asia/Seoul": "KR", "Asia/Singapore": "SG",
      "Asia/Hong_Kong": "HK", "Asia/Taipei": "TW", "Asia/Jakarta": "ID",
      "Asia/Manila": "PH", "Asia/Bangkok": "TH", "Asia/Ho_Chi_Minh": "VN",
      "Asia/Kuala_Lumpur": "MY", "Asia/Karachi": "PK", "Asia/Dhaka": "BD",
      "Asia/Colombo": "LK", "Asia/Kathmandu": "NP", "Asia/Jerusalem": "IL",
      "Asia/Tel_Aviv": "IL", "Asia/Dubai": "AE", "Asia/Riyadh": "SA",
      "Australia/Sydney": "AU", "Australia/Melbourne": "AU", "Australia/Brisbane": "AU",
      "Australia/Perth": "AU", "Australia/Adelaide": "AU", "Pacific/Auckland": "NZ",
      "Africa/Johannesburg": "ZA", "Africa/Lagos": "NG", "Africa/Nairobi": "KE",
      "Africa/Cairo": "EG", "Africa/Casablanca": "MA", "Africa/Accra": "GH",
    };
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
      const hit = tz && TZ_TO_ISO2[tz];
      if (hit && PARTIES_BY_COUNTRY[hit]) return hit;
      if (tz && tz.startsWith("America/")) return "US";
      if (tz && tz.startsWith("Australia/")) return "AU";
    } catch (_) {}
    return "US";
  }

  function updateCountryMeta() {
    const c = document.getElementById("setup-country").value;
    state.country = c;
    const pr = resolvePrior(c);
    document.getElementById("setup-country-meta").textContent = `${pr.region}`;
  }

  function updateLengthSegmented(val) {
    if (String(val) === "adaptive") {
      state.adaptiveMode = true;
      state.targetLen = 48;
    } else {
      state.adaptiveMode = false;
      state.targetLen = Number(val) || 36;
    }
    document.querySelectorAll(".len-seg").forEach(btn => {
      const active = state.adaptiveMode ? btn.dataset.len === "adaptive" : Number(btn.dataset.len) === state.targetLen;
      btn.setAttribute("aria-checked", active ? "true" : "false");
      btn.setAttribute("tabindex", active ? "0" : "-1");
      if (active) {
        btn.className = "len-seg rounded-xl border-2 border-ink bg-ink text-white px-3 py-3 text-center transition-all min-h-[64px] flex flex-col items-center justify-center shadow-sm";
        btn.querySelector(".len-title").className = "len-title text-sm font-bold text-white";
        btn.querySelector(".len-sub").className = "len-sub text-[11px] text-stone-300 mt-0.5";
      } else {
        btn.className = "len-seg rounded-xl border border-hairline bg-alabaster/50 hover:border-stone-400 px-3 py-3 text-center transition-all min-h-[64px] flex flex-col items-center justify-center";
        btn.querySelector(".len-title").className = "len-title text-sm font-bold text-ink";
        btn.querySelector(".len-sub").className = "len-sub text-[11px] text-stonewarm mt-0.5";
      }
    });
  }

  // ==================== START LIVE ADAPTIVE CAT ====================
  function startCat(keepFriend = false) {
    if (typeof window !== "undefined" && window.location.hash.startsWith("#r=") && typeof history !== "undefined" && typeof history.replaceState === "function") {
      try { history.replaceState({ view: "setup" }, "", window.location.pathname + window.location.search); } catch (_) {}
    }
    state.viewingShared = false;
    if (!keepFriend) state.friendProfile = null;
    state._comparingFriend = false;
    state.showFlaggedMatches = false;
    state.country = document.getElementById("setup-country").value;
    state.includeTier3 = document.getElementById("setup-tier3").checked;
    state.responses = {};
    state.skippedSet = new Set();
    state.skippedCount = 0;
    state.poolExhausted = false;
    state.lastShownItemId = null;
    state.itemShownAt = 0;
    state.itemLatencies = {};
    state.answerOrder = [];
    state.salience = [];
    state.salienceWeights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    const SEED_TARGET_POL = { C2: 1, C3: -1, C4: 1, C5: -1 };
    state.queue = CORE_DIMS.map(d => {
      const fullPool = CORE_BY_DIM[d];
      const wantPol = SEED_TARGET_POL[d];
      const polPool = wantPol ? fullPool.filter(it => it.pol === wantPol) : fullPool;
      const pool = polPool.length ? polPool : fullPool;
      const seedIt = pool.reduce((best, it) => {
        const mb = Math.abs((it.b[0] + it.b[1] + it.b[2] + it.b[3]) / 4);
        const bb = Math.abs((best.b[0] + best.b[1] + best.b[2] + best.b[3]) / 4);
        if (Math.abs(mb - bb) > 1e-6) return mb < bb ? it : best;
        return it.a > best.a ? it : best;
      }, pool[0]);
      return { kind: "item", id: seedIt.id };
    });
    state.cursor = 0;
    setView("quiz");
    renderQuizStep();
  }

  function ensureNextAdaptiveStep() {
    if (state.cursor < state.queue.length) return;
    const tier1InQueue = state.queue.filter(q => q.kind === "item" && ITEMS_BY_ID[q.id].tier.startsWith("Tier 1"));
    const pr = resolvePrior(state.country);
    const { obs } = extractCoreObs(state.responses);
    const fit = fit7DMap(obs, pr.mat);
    const answeredCore = obs.length;
    const maxSe = Math.max(...fit.se.slice(0, 6));

    let needMoreCore = false;
    if (state.adaptiveMode) {
      // Precision-Adaptive mode: run at least 18 answered items, stop when max SE <= 0.48 or 48 answered
      needMoreCore = (answeredCore < 18) || (maxSe > 0.48 && answeredCore < 48);
    } else {
      needMoreCore = answeredCore < state.targetLen;
    }

    if (needMoreCore) {
      const adminSet = new Set(tier1InQueue.map(q => q.id));
      const dimCounts = [0, 0, 0, 0, 0, 0];
      for (const ob of obs) dimCounts[ob.dIdx]++;
      const nextIt = selectNextCatItem(adminSet, fit.x, fit.cov, dimCounts, state.skippedSet);
      if (nextIt) {
        state.queue.push({ kind: "item", id: nextIt.id });
        return;
      } else if (!state.poolExhausted) {
        state.poolExhausted = true;
        showToast("All 96 core & reserve items have been shown or skipped — finalizing your assessment.");
      }
    }
    if (!state.queue.some(q => q.kind === "salience")) {
      state.queue.push({ kind: "salience", id: "SAL-TOP3" });
      if (state.includeTier3) {
        for (const it of (TIER3_BY_DIM["M6"] || []).filter(x => ["M6-05","M6-06","M6-07","M6-08"].includes(x.id))) {
          state.queue.push({ kind: "item", id: it.id });
        }
        for (const it of (TIER3_BY_DIM["M7"] || []).slice(0, 4)) {
          state.queue.push({ kind: "item", id: it.id });
        }
        state.queue.push({ kind: "m1screen", id: "M1-SCREEN" });
        for (const it of (TIER3_BY_DIM["M5"] || []).slice(0, 4)) {
          state.queue.push({ kind: "item", id: it.id });
        }
      }
    }
  }

  function renderQuizStep(skipFocus = false) {
    ensureNextAdaptiveStep();
    const step = state.queue[state.cursor];
    if (!step) { finalizeAndShowResults(); return; }

    const tr = t();
    const pr = resolvePrior(state.country);
    const { obs } = extractCoreObs(state.responses);
    const { se } = fit7DMap(obs, pr.mat);
    const meanSe = se.slice(0, 6).reduce((a, b) => a + b, 0) / 6;
    const maxSe = Math.max(...se.slice(0, 6));
    const pbar = document.getElementById("quiz-progress-bar");
    if (state.adaptiveMode) {
      const itemNum = obs.length + 1;
      const targetMet = obs.length >= 18 && maxSe <= 0.48;
      document.getElementById("lbl-q-word").textContent = "Item";
      document.getElementById("quiz-progress-text").textContent =
        `${itemNum} · Precision: ±${maxSe.toFixed(2)} → target ±0.48${targetMet ? " ✓" : ""}`;
      document.getElementById("quiz-se-text").textContent = `±${maxSe.toFixed(2)} max SE`;
      const seProg = Math.max(0, Math.min(1, (0.95 - maxSe) / (0.95 - 0.48)));
      const countProg = Math.min(1, obs.length / 48);
      const pct = Math.max(4, Math.min(100, Math.round(Math.max(seProg, countProg) * 100)));
      pbar.style.width = `${pct}%`;
      pbar.setAttribute("aria-valuenow", String(pct));
    } else {
      document.getElementById("lbl-q-word").textContent = "Question";
      const totalSteps = state.targetLen + 1 + (state.includeTier3 ? (state.responses["M1-SCREEN"] === 1 ? 17 : 13) : 0);
      const answeredShown = Math.min(totalSteps, state.cursor + 1 - state.skippedCount);
      const pct = Math.min(100, Math.round((Math.max(1, answeredShown) / totalSteps) * 100));
      document.getElementById("quiz-progress-text").textContent =
        `${Math.max(1, answeredShown)} / ${totalSteps}${state.skippedCount > 0 ? ` (${state.skippedCount} skipped)` : ""}`;
      pbar.style.width = `${pct}%`;
      pbar.setAttribute("aria-valuenow", String(pct));
      document.getElementById("quiz-se-text").textContent =
        meanSe < 0.43 ? tr.precLevels[3] : meanSe < 0.52 ? tr.precLevels[2] : meanSe < 0.65 ? tr.precLevels[1] : tr.precLevels[0];
    }

    const card = document.getElementById("quiz-card");
    document.getElementById("btn-quiz-prev").disabled = state.cursor === 0;
    if (!skipFocus && state.view === "quiz" && card && typeof card.focus === "function") {
      try { card.focus({ preventScroll: true }); } catch (_) { card.focus(); }
    }

    if (step.kind === "salience") {
      document.getElementById("quiz-stage-badge").textContent = "Final Step";
      document.getElementById("quiz-dim-badge").textContent = "Top Priorities";
      card.innerHTML = `
        <div class="space-y-2">
          <h2 class="font-editorial text-2xl sm:text-3xl font-semibold text-ink">Which 3 issues matter most to you?</h2>
          <p class="text-xs sm:text-sm text-stonewarm">Select up to 3 priorities to give them extra weight in your political party matches.</p>
        </div>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
          ${CORE_DIMS.map(d => {
            const active = state.salience.includes(d);
            const dl = tr.dims[d];
            return `<button data-dim="${d}" type="button" aria-pressed="${active ? "true" : "false"}" class="sal-btn text-left p-4 rounded-xl border-2 transition-all min-h-[68px] ${active ? "border-ink bg-ink text-white shadow-sm" : "border-hairline bg-alabaster/40 hover:border-stone-400 text-ink"}">
              <div class="flex items-center justify-between">
                <span class="font-bold text-sm">${escapeHtml(dl.name)}</span>
                ${active ? '<span class="text-xs font-mono">1.5&times;</span>' : ''}
              </div>
              <div class="text-xs ${active ? "text-stone-300" : "text-stonewarm"} mt-1">${escapeHtml(dl.left)} &harr; ${escapeHtml(dl.right)}</div>
            </button>`;
          }).join("")}
        </div>
      `;
      card.querySelectorAll(".sal-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const d = btn.dataset.dim;
          if (state.salience.includes(d)) state.salience = state.salience.filter(x => x !== d);
          else if (state.salience.length < 3) state.salience.push(d);
          else showToast("Maximum 3 priority dimensions selected.");
          renderQuizStep(true);
          const refocusBtn = card.querySelector(`.sal-btn[data-dim="${d}"]`);
          if (refocusBtn && typeof refocusBtn.focus === "function") refocusBtn.focus();
        });
      });
      document.getElementById("btn-quiz-next").disabled = false;
      document.getElementById("btn-quiz-next").textContent = state.includeTier3 ? tr.nextBtn : tr.calcBtn;
      return;
    }

    if (step.kind === "m1screen") {
      document.getElementById("quiz-stage-badge").textContent = "Bonus Questions";
      document.getElementById("quiz-dim-badge").textContent = "Party Feelings";
      const curVal = state.responses["M1-SCREEN"];
      const opts = [
        { v: 1, t: "Yes — I feel closer to one political party or movement than others" },
        { v: 2, t: "No — I do not identify with any political party (skip warmth items)" },
        { v: 99, t: "Prefer not to say" },
      ];
      card.innerHTML = `
        <div class="space-y-2">
          <h2 class="font-editorial text-2xl sm:text-3xl font-semibold text-ink">Do you generally feel closer to any political party or movement?</h2>
          <p class="text-xs sm:text-sm text-stonewarm">If you do not identify with a party, we skip partisan warmth questions automatically.</p>
        </div>
        <div class="space-y-2.5">
          ${opts.map(o => `<button data-m1s="${o.v}" type="button" aria-pressed="${curVal === o.v ? "true" : "false"}" class="m1s-btn w-full text-left p-4 rounded-xl border-2 text-sm font-semibold transition-all min-h-[52px] ${curVal === o.v ? "border-ink bg-ink text-white" : "border-hairline bg-alabaster/40 hover:border-stone-400 text-ink"}">${o.t}</button>`).join("")}
        </div>
      `;
      card.querySelectorAll(".m1s-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const val = Number(btn.dataset.m1s);
          state.responses["M1-SCREEN"] = val;
          const m1Ids = ["M1-01", "M1-02", "M1-07", "M1-08"];
          state.queue = state.queue.filter(q => !(q.kind === "item" && m1Ids.includes(q.id)));
          if (val === 1) {
            const sIdx = state.queue.findIndex(q => q.kind === "m1screen");
            const m1Steps = m1Ids.filter(id => ITEMS_BY_ID[id]).map(id => ({ kind: "item", id }));
            if (sIdx >= 0) state.queue.splice(sIdx + 1, 0, ...m1Steps);
          } else {
            m1Ids.forEach(id => { delete state.responses[id]; });
          }
          renderQuizStep();
        });
      });
      document.getElementById("btn-quiz-next").disabled = curVal == null;
      document.getElementById("btn-quiz-next").textContent = tr.nextBtn;
      return;
    }

    const it = ITEMS_BY_ID[step.id];
    const curVal = state.responses[it.id];
    document.getElementById("quiz-stage-badge").textContent = it.tier.startsWith("Tier 1") ? "Core Question" : "Bonus Question";
    document.getElementById("quiz-dim-badge").textContent = tr.dims[it.dim] ? tr.dims[it.dim].name : (it.dim === "M1" ? "Party Feelings" : "Future Policy");

    const ex = (DATA.eli5 && DATA.eli5[it.id]) || null;
    const eli5BtnHtml = ex ? `<button id="btn-eli5-toggle" type="button" aria-expanded="false" aria-controls="eli5-box" class="inline-flex items-center gap-1 text-[11px] font-semibold px-2.5 py-1 rounded-full border border-hairline bg-alabaster hover:bg-stone-200/70 text-ink transition-colors shrink-0"><span class="inline-flex items-center justify-center w-4 h-4 rounded-full bg-ink text-white text-[10px] font-bold">?</span><span>Explain simply</span></button>` : "";
    const eli5BoxHtml = ex ? `<div id="eli5-box" class="hidden rounded-xl bg-alabaster/80 border border-hairline p-3.5 sm:p-4 text-xs sm:text-[13px] text-ink space-y-1.5 leading-relaxed"><div><span class="font-bold text-ink">In plain English:</span> ${escapeHtml(ex.eli5)}</div><div class="text-stonewarm"><span class="font-semibold text-ink">What the options mean:</span> ${escapeHtml(ex.sides)}</div><div class="text-[11px] text-stonewarm pt-1 border-t border-hairline">Pick <span class="font-semibold text-ink">Mixed / Balanced</span> if you see both sides and favor a middle ground; use <span class="font-semibold text-ink">No opinion</span> if you are unsure.</div></div>` : "";
    const wireEli5Toggle = () => {
      const tbtn = document.getElementById("btn-eli5-toggle");
      const box = document.getElementById("eli5-box");
      if (tbtn && box) {
        tbtn.addEventListener("click", () => {
          const open = box.classList.toggle("hidden") === false;
          tbtn.setAttribute("aria-expanded", open ? "true" : "false");
        });
      }
    };

    if (it.type === "warmth_bar_0_10_segmented") {
      card.innerHTML = `
        <div class="space-y-2">
          <div class="flex items-center justify-between gap-2">
            <div class="text-[11px] font-bold uppercase tracking-wider text-stonewarm">Warmth Scale (0 = Very Cold, 10 = Very Warm)</div>
            ${eli5BtnHtml}
          </div>
          <h2 class="font-editorial text-2xl sm:text-3xl font-semibold text-ink leading-snug">${escapeHtml(it.prompt)}</h2>
          ${eli5BoxHtml}
        </div>
        <div class="grid grid-cols-6 sm:grid-cols-11 gap-1.5 pt-2">
          ${Array.from({ length: 11 }, (_, v) => {
            const active = curVal === v;
            return `<button data-v="${v}" type="button" aria-pressed="${active ? "true" : "false"}" class="ans-btn py-3 rounded-xl border-2 text-center text-sm font-bold transition-all min-h-[46px] ${active ? "border-ink bg-ink text-white shadow-sm" : "border-hairline bg-alabaster/50 hover:border-stone-400 text-ink"}">${v}</button>`;
          }).join("")}
        </div>
        <div class="flex justify-between text-[11px] font-medium text-stonewarm">
          <span>0 &mdash; Very Cold</span>
          <span>5 &mdash; Neutral</span>
          <span>10 &mdash; Very Warm</span>
        </div>
        <div class="flex items-center justify-end gap-2 pt-2 border-t border-hairline">
          <button data-v="98" type="button" aria-pressed="${curVal === 98 ? "true" : "false"}" class="ans-btn text-xs px-3 py-1.5 rounded-lg border min-h-[36px] ${curVal === 98 ? "border-ink bg-ink text-white" : "border-hairline text-stonewarm hover:bg-stone-100"}">${tr.noOpinion}</button>
          <button data-v="99" type="button" aria-pressed="${curVal === 99 ? "true" : "false"}" class="ans-btn text-xs px-3 py-1.5 rounded-lg border min-h-[36px] ${curVal === 99 ? "border-ink bg-ink text-white" : "border-hairline text-stonewarm hover:bg-stone-100"}">${tr.skipQ}</button>
        </div>
      `;
      wireEli5Toggle();
      card.querySelectorAll(".ans-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          state.responses[it.id] = Number(btn.dataset.v);
          renderQuizStep();
        });
      });
      document.getElementById("btn-quiz-next").disabled = curVal == null;
      document.getElementById("btn-quiz-next").textContent = state.cursor === state.queue.length - 1 ? tr.calcBtn : tr.nextBtn;
      return;
    }

    const isFC = it.type === "bipolar_forced_choice_5pt";
    let bodyHtml = "";
    if (isFC) {
      bodyHtml = `
        <div class="flex items-center justify-between gap-2">
          <div class="text-[11px] font-bold uppercase tracking-wider text-stonewarm">Which viewpoint is closer to your own?</div>
          ${eli5BtnHtml}
        </div>
        ${eli5BoxHtml}
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
          <div class="p-4 sm:p-5 rounded-xl bg-sky-50/50 border border-sky-200/70">
            <div class="text-[11px] font-extrabold text-sky-800 uppercase tracking-wider mb-1.5">Viewpoint A</div>
            <p class="font-editorial text-base sm:text-lg text-ink leading-relaxed">${escapeHtml(it.sa)}</p>
          </div>
          <div class="p-4 sm:p-5 rounded-xl bg-indigo-50/50 border border-indigo-200/70">
            <div class="text-[11px] font-extrabold text-indigo-800 uppercase tracking-wider mb-1.5">Viewpoint B</div>
            <p class="font-editorial text-base sm:text-lg text-ink leading-relaxed">${escapeHtml(it.sb)}</p>
          </div>
        </div>
      `;
    } else {
      bodyHtml = `
        <div class="flex items-center justify-between gap-2">
          <div class="text-[11px] font-bold uppercase tracking-wider text-stonewarm">How strongly do you agree or disagree?</div>
          ${eli5BtnHtml}
        </div>
        <h2 class="font-editorial text-2xl sm:text-[1.75rem] font-medium text-ink leading-snug">&ldquo;${escapeHtml(it.prompt)}&rdquo;</h2>
        ${eli5BoxHtml}
      `;
    }

    const btnStyles = isFC
      ? [
          { active: "border-sky-700 bg-sky-700 text-white shadow-sm", idle: "border-sky-200 bg-sky-50/60 text-sky-950 hover:bg-sky-700 hover:text-white hover:border-sky-700" },
          { active: "border-sky-600 bg-sky-600 text-white shadow-sm", idle: "border-hairline bg-white text-ink hover:bg-sky-600 hover:text-white hover:border-sky-600" },
          { active: "border-stone-700 bg-stone-700 text-white shadow-sm", idle: "border-hairline bg-alabaster text-stonewarm hover:bg-stone-700 hover:text-white hover:border-stone-700" },
          { active: "border-indigo-600 bg-indigo-600 text-white shadow-sm", idle: "border-hairline bg-white text-ink hover:bg-indigo-600 hover:text-white hover:border-indigo-600" },
          { active: "border-indigo-700 bg-indigo-700 text-white shadow-sm", idle: "border-indigo-200 bg-indigo-50/60 text-indigo-950 hover:bg-indigo-700 hover:text-white hover:border-indigo-700" },
        ]
      : [
          { active: "border-rose-700 bg-rose-700 text-white shadow-sm", idle: "border-rose-200 bg-rose-50/60 text-rose-950 hover:bg-rose-700 hover:text-white hover:border-rose-700" },
          { active: "border-rose-600 bg-rose-600 text-white shadow-sm", idle: "border-hairline bg-white text-ink hover:bg-rose-600 hover:text-white hover:border-rose-600" },
          { active: "border-stone-700 bg-stone-700 text-white shadow-sm", idle: "border-hairline bg-alabaster text-stonewarm hover:bg-stone-700 hover:text-white hover:border-stone-700" },
          { active: "border-emerald-600 bg-emerald-600 text-white shadow-sm", idle: "border-hairline bg-white text-ink hover:bg-emerald-600 hover:text-white hover:border-emerald-600" },
          { active: "border-emerald-700 bg-emerald-700 text-white shadow-sm", idle: "border-emerald-200 bg-emerald-50/60 text-emerald-950 hover:bg-emerald-700 hover:text-white hover:border-emerald-700" },
        ];
    const labels = isFC ? tr.fcLabels : tr.agreeLabels;

    card.innerHTML = `
      ${bodyHtml}
      <div class="grid grid-cols-1 sm:grid-cols-5 gap-2.5 pt-2" role="radiogroup" aria-label="${isFC ? "Viewpoint choice" : "Agreement scale"}">
        ${[1, 2, 3, 4, 5].map((v, idx) => `
          <button data-val="${v}" type="button" role="radio" aria-checked="${curVal === v ? "true" : "false"}" tabindex="${(curVal === v || (curVal == null && idx === 0)) ? "0" : "-1"}" class="likert-btn py-3.5 px-2.5 rounded-xl border-2 text-center font-bold text-xs sm:text-[13px] transition-all duration-150 min-h-[50px] flex flex-col items-center justify-center ${curVal === v ? btnStyles[idx].active : btnStyles[idx].idle}">
            <span>${labels[idx]}</span>
          </button>
        `).join("")}
      </div>
      <div class="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-hairline text-xs">
        <span class="text-[11px] text-stonewarm">${isFC ? "Balanced (Both) = see both sides" : "Mixed / Balanced = see both sides"} &middot; Skipping leaves your score unchanged</span>
        <button id="btn-quiz-skip" type="button" class="px-3.5 py-1.5 rounded-lg border border-hairline bg-alabaster/60 hover:bg-stone-200/70 text-stonewarm hover:text-ink text-xs font-medium min-h-[36px] transition-colors">
          Skip / No opinion &rarr;
        </button>
      </div>
    `;

    wireEli5Toggle();
    if (state.lastShownItemId !== it.id) { state.lastShownItemId = it.id; state.itemShownAt = (typeof performance !== "undefined") ? performance.now() : 0; }
    const selectLikert = (val, { autoAdvance = true, focusVal = null } = {}) => {
      const prevVal = state.responses[it.id];
      if (state.itemShownAt > 0 && state.itemLatencies[it.id] === undefined && typeof performance !== 'undefined') {
        state.itemLatencies[it.id] = Math.max(0, Math.round(performance.now() - state.itemShownAt));
      }
      state.skippedSet.delete(it.id);
      state.skippedCount = state.skippedSet.size;
      state.responses[it.id] = val;
      if (!state.answerOrder.includes(it.id)) state.answerOrder.push(it.id);
      if (prevVal !== undefined && prevVal !== val && it.tier.startsWith("Tier 1") && state.cursor < state.queue.length - 1) {
        const droppedIds = new Set(state.queue.slice(state.cursor + 1).filter(q => q.kind === "item").map(q => q.id));
        state.queue = state.queue.slice(0, state.cursor + 1);
        for (const did of droppedIds) delete state.responses[did];
        state.answerOrder = state.answerOrder.filter(id => !droppedIds.has(id));
      }
      const autoAdv = document.getElementById("chk-auto-advance");
      clearTimeout(state._advTimer);
      if (autoAdvance && autoAdv && autoAdv.checked) {
        renderQuizStep(true);
        state._advTimer = setTimeout(() => {
          if (state.view === "quiz") {
            state.cursor++;
            renderQuizStep();
          }
        }, 150);
      } else {
        renderQuizStep(focusVal !== null);
        if (focusVal !== null) {
          const targetBtn = card.querySelector(`.likert-btn[data-val="${focusVal}"]`);
          if (targetBtn && typeof targetBtn.focus === "function") targetBtn.focus();
        }
      }
    };

    const likertBtns = Array.from(card.querySelectorAll(".likert-btn"));
    likertBtns.forEach((btn, bIdx) => {
      btn.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowRight" || ev.key === "ArrowDown") {
          ev.preventDefault();
          ev.stopPropagation();
          const nextVal = Number(likertBtns[(bIdx + 1) % likertBtns.length].dataset.val);
          selectLikert(nextVal, { autoAdvance: false, focusVal: nextVal });
        } else if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
          ev.preventDefault();
          ev.stopPropagation();
          const prevVal = Number(likertBtns[(bIdx - 1 + likertBtns.length) % likertBtns.length].dataset.val);
          selectLikert(prevVal, { autoAdvance: false, focusVal: prevVal });
        }
      });
      btn.addEventListener("click", () => {
        selectLikert(Number(btn.dataset.val), { autoAdvance: true });
      });
    });

    const skipBtn = document.getElementById("btn-quiz-skip");
    if (skipBtn) {
      skipBtn.addEventListener("click", () => {
        clearTimeout(state._advTimer);
        state.skippedSet.add(it.id);
        delete state.responses[it.id];
        state.answerOrder = state.answerOrder.filter(id => id !== it.id);
        state.skippedCount = state.skippedSet.size;
        state.cursor++;
        renderQuizStep();
      });
    }

    document.getElementById("btn-quiz-next").disabled = curVal == null;
    const isLast = state.cursor === state.queue.length - 1 && state.queue.some(q => q.kind === "salience");
    document.getElementById("btn-quiz-next").textContent = isLast ? tr.calcBtn : tr.nextBtn;
  }

  // ==================== SCORING & RESULTS ====================
  function buildReport(countryIso2) {
    const pr = resolvePrior(countryIso2);
    const { obs, counts, offscale } = extractCoreObs(state.responses);
    const fit = fit7DMap(obs, pr.mat);
    const theta6 = fit.x.slice(0, 6);
    const se6 = fit.se.slice(0, 6);
    const etaAcq = fit.x[6];
    const seEta = fit.se[6];
    const covPost6 = fit.cov.slice(0, 6).map(r => r.slice(0, 6));
    const order = state.answerOrder.length > 0 ? state.answerOrder : state.queue.filter(q => q.kind === "item").map(q => q.id);
    const totalMissing = offscale + (state.skippedSet ? state.skippedSet.size : 0);
    const hygiene = computeHygiene(obs, fit.x, totalMissing, order, fit.cov, state.itemLatencies);
    const dimsCovered = CORE_DIMS.filter(d => counts[d] >= 1).length;
    const eligible = obs.length >= 18 && dimsCovered >= 4;
    const matches = eligible ? matchParties(theta6, se6, state.compareCountry, state.salienceWeights, 5, false, "ALL", covPost6) : [];
    const tier3 = scoreTier3(state.responses);
    return {
      version: DATA.version,
      country: countryIso2,
      compareCountry: state.compareCountry,
      region: pr.region,
      priorSource: pr.source,
      totalObs: obs.length,
      skippedCount: state.skippedCount || 0,
      eligible,
      theta6, se6, covPost6, etaAcq, seEta,
      salience: [...state.salience],
      salienceWeights: [...state.salienceWeights],
      hygiene,
      matches,
      tier3,
    };
  }

  function syncSalienceWeightsFromTop3() {
    state.salienceWeights = CORE_DIMS.map(d => (state.salience.includes(d) ? 1.5 : 1.0));
  }

  function finalizeAndShowResults() {
    state.compareCountry = state.country;
    syncSalienceWeightsFromTop3();
    state.percentileRegion = "AUTO";
    state.lastReport = buildReport(state.country);
    document.getElementById("res-country-switch").value = state.compareCountry;
    renderResults();
    setView("results");
  }

  function renderGlobalExplorer() {
    const r = state.lastReport;
    if (!r) return;
    const tr = t();
    const regions = ["ALL", ...Object.keys(DATA.priors.regions)];

    // Update SVG region highlight fills (theme-aware)
    const darkMap = isDarkTheme();
    document.querySelectorAll("#world-region-svg line").forEach(ln => ln.setAttribute("stroke", darkMap ? "#2E2C28" : "#E6E2DA"));
    document.querySelectorAll("#world-region-svg .map-region").forEach(el => {
      const reg = el.dataset.reg;
      const isSel = state.globalRegion !== "ALL" && state.globalRegion === reg;
      el.setAttribute("aria-pressed", isSel ? "true" : "false");
      if (state.globalRegion === "ALL") {
        el.setAttribute("fill", darkMap ? "#363430" : "#CFCBC3");
        el.setAttribute("stroke", darkMap ? "#9C968C" : "#78736A");
      } else if (isSel) {
        el.setAttribute("fill", darkMap ? "#FAF8F5" : "#141413");
        el.setAttribute("stroke", darkMap ? "#141413" : "#FAF8F5");
      } else {
        el.setAttribute("fill", darkMap ? "#262522" : "#DDD9D1");
        el.setAttribute("stroke", darkMap ? "#7E7970" : "#78736A");
      }
    });
    const MAP_LBL_TO_REG = {
      "North America": "North America", "Latin America": "Latin America",
      "W. Europe": "Western Europe", "E. Europe": "Eastern Europe",
      "MENA": "MENA", "Sub-Saharan Africa": "Sub-Saharan Africa",
      "East & South Asia": "East & South Asia", "Oceania": "Oceania",
    };
    document.querySelectorAll("#world-region-svg text").forEach(txt => {
      const rawLbl = txt.textContent.trim();
      const fullReg = txt.getAttribute("data-reg") || MAP_LBL_TO_REG[rawLbl] || rawLbl;
      const isSel = state.globalRegion !== "ALL" && state.globalRegion === fullReg;
      txt.setAttribute("fill", isSel ? (darkMap ? "#141413" : "#FAF8F5") : (darkMap ? "#FAF8F5" : "#141413"));
    });

    // Region filter pills
    const pillsEl = document.getElementById("global-region-pills");
    pillsEl.innerHTML = regions.map(reg => {
      const active = state.globalRegion === reg;
      const label = reg === "ALL" ? tr.allRegions : reg;
      return `<button data-reg="${escapeHtml(reg)}" type="button" aria-pressed="${active ? "true" : "false"}" class="reg-pill px-3 py-1.5 rounded-full text-xs font-semibold transition-colors min-h-[34px] ${active ? "bg-ink text-white" : "bg-alabaster border border-hairline text-stonewarm hover:text-ink hover:border-stone-400"}">${escapeHtml(label)}</button>`;
    }).join("");
    pillsEl.querySelectorAll(".reg-pill").forEach(btn => {
      btn.addEventListener("click", () => {
        state.globalRegion = btn.dataset.reg;
        renderGlobalExplorer();
      });
    });

    const grid = document.getElementById("global-matches-grid");
    if (!r.eligible) {
      grid.innerHTML = `<div class="col-span-full text-xs text-stonewarm py-4 text-center">Complete at least 18 questions to unlock global party matching across 144 countries.</div>`;
      return;
    }

    const COUNTRY_ALIASES = {
      TR: ["turkiye", "türkiye"], DE: ["deutschland"], BR: ["brasil"], ES: ["espana", "españa"],
      JP: ["日本", "nihon", "nippon"], RU: ["россия", "rossiya"], EG: ["مصر", "misr"],
      IN: ["भारत", "bharat"], CN: ["中国", "zhongguo"], KR: ["한국", "대한민국", "hanguk", "south korea"],
      FR: ["franca", "frança"], IT: ["italia"], PL: ["polska"], SE: ["sverige"], NO: ["norge"],
      DK: ["danmark"], FI: ["suomi"], GR: ["ελλαδα", "ελλάδα", "ellada"], UA: ["україна", "ukrayina"],
      IL: ["ישראל", "yisrael"], IR: ["ایران"], SA: ["السعودية"], AT: ["osterreich", "österreich"],
      CH: ["schweiz", "suisse", "svizzera"], BE: ["belgie", "belgië", "belgique"], NL: ["nederland", "holland"],
      CZ: ["cesko", "česko", "czechia"], HU: ["magyarorszag", "magyarország"], RO: ["romania", "românia"],
      BG: ["българия"], HR: ["hrvatska"], RS: ["srbija", "србија"], SI: ["slovenija"], SK: ["slovensko"],
      LT: ["lietuva"], LV: ["latvija"], EE: ["eesti"], MX: ["mexico", "méxico"], PE: ["peru", "perú"],
      VN: ["viet nam", "việt nam"], TH: ["ประเทศไทย"], PH: ["pilipinas"], PK: ["پاکستان"],
      BD: ["বাংলাদেশ"], MA: ["maroc", "المغرب"], DZ: ["الجزائر"], TN: ["تونس"], NZ: ["aotearoa"],
      GB: ["uk", "britain", "great britain", "england"], US: ["usa", "america", "united states of america"],
      TW: ["台灣", "臺灣"],
    };
    const PARTY_ALIASES = {
      FR: ["lfi", "la france insoumise", "melenchon", "mélenchon", "rn", "rassemblement national", "macron", "renaissance", "lrem", "lr", "ps"],
      DE: ["afd", "cdu", "csu", "spd", "fdp", "grune", "grüne", "die linke", "bsw"],
      GB: ["tories", "conservatives", "labour", "lib dems", "reform uk", "snp"],
      US: ["gop", "republicans", "democrats", "dsa", "maga", "libertarian"],
      IN: ["bjp", "inc", "congress", "aap", "aam aadmi", "cpim", "dmk", "tmc"],
      ZA: ["anc", "da", "eff", "mk party", "ifp"],
      JP: ["ldp", "cdp", "komeito", "jcp"],
      BR: ["pt", "pl", "psdb", "psol", "bolsonaro", "lula"],
      MX: ["morena", "pan", "pri", "mc"],
      TR: ["akp", "chp", "mhp", "dem", "hdp", "iyi"],
      IL: ["likud", "yesh atid", "shas"],
      HU: ["fidesz", "tisza", "dk", "jobbik"],
      TW: ["dpp", "kmt", "tpp"],
      AU: ["labor", "alp", "coalition", "greens", "one nation", "teal"],
      CA: ["liberals", "conservatives", "ndp", "bloc quebecois", "bloc québécois"],
    };
    const normStr = s => String(s || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
    const q = normStr((state.globalSearch || "").trim());
    let candidateCodes = [];
    if (q) {
      const scored = [];
      for (const c of Object.keys(PARTIES_BY_COUNTRY)) {
        const name = normStr(DATA.iso2_names[c] || c);
        const cLow = c.toLowerCase();
        const cAliases = (COUNTRY_ALIASES[c] || []).map(normStr);
        const pAliases = (PARTY_ALIASES[c] || []).map(normStr);
        const allParties = [...(PARTIES_BY_COUNTRY[c] || []), ...(SUPPLEMENTAL_PARTIES[c] || [])];
        let rank = 99;
        if (cLow === q || name === q || cAliases.includes(q)) rank = 0;
        else if (allParties.some(p => normStr(p.p) === q) || pAliases.includes(q)) rank = 1;
        else if (name.startsWith(q) || cAliases.some(al => al.startsWith(q))) rank = 2;
        else if (allParties.some(p => normStr(p.p).startsWith(q) || normStr(p.full).startsWith(q)) || pAliases.some(al => al.startsWith(q))) rank = 3;
        else if (
          name.includes(q) ||
          cAliases.some(al => al.includes(q)) ||
          pAliases.some(al => al.includes(q)) ||
          allParties.some(p => normStr(p.p).includes(q) || normStr(p.full).includes(q))
        ) rank = 4;
        if (rank < 99) scored.push({ c, rank, name });
      }
      scored.sort((a, b) => (a.rank !== b.rank ? a.rank - b.rank : a.name.localeCompare(b.name)));
      candidateCodes = scored.map(s => s.c);
    } else if (state.globalRegion === "ALL") {
      candidateCodes = FEATURED_GLOBAL_COUNTRIES.filter(c => PARTIES_BY_COUNTRY[c]);
    } else {
      candidateCodes = Object.keys(PARTIES_BY_COUNTRY)
        .filter(c => DATA.priors.iso2_to_region[c] === state.globalRegion || (PARTIES_BY_COUNTRY[c][0] && PARTIES_BY_COUNTRY[c][0].r === state.globalRegion))
        .sort((a, b) => (DATA.iso2_names[a] || a).localeCompare(DATA.iso2_names[b] || b));
    }

    const statusEl = document.getElementById("global-matches-status");
    if (statusEl) {
      if (candidateCodes.length > 18) {
        statusEl.textContent = `Showing top 18 of ${candidateCodes.length} matching countries`;
        statusEl.classList.remove("hidden");
      } else if (q && candidateCodes.length > 0) {
        statusEl.textContent = `${candidateCodes.length} matching ${candidateCodes.length === 1 ? "country" : "countries"}`;
        statusEl.classList.remove("hidden");
      } else {
        statusEl.textContent = "";
        statusEl.classList.add("hidden");
      }
    }

    const cards = candidateCodes.slice(0, 18).map(c => {
      const top = matchParties(r.theta6, r.se6, c, state.salienceWeights, 1, false, "ALL", r.covPost6 || null)[0];
      if (!top) return "";
      const cName = DATA.iso2_names[c] || c;
      const isCurrent = c === r.compareCountry;
      return `
        <button data-iso="${escapeHtml(c)}" type="button" class="global-c-card text-left p-3.5 rounded-xl border transition-all flex flex-col justify-between min-h-[84px] ${isCurrent ? "border-ink bg-alabaster shadow-sm" : "border-hairline bg-white hover:border-ink/40"}">
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-bold text-stonewarm uppercase tracking-wider truncate">${escapeHtml(cName)}</span>
            <span class="font-mono text-xs font-bold text-ink bg-alabaster px-2 py-0.5 rounded-full border border-hairline">${top.matchPct.toFixed(0)}%</span>
          </div>
          <div class="mt-2">
            <div class="text-sm font-bold text-ink truncate">${escapeHtml(top.p)} <span class="font-mono text-[10px] font-normal text-stonewarm">(${escapeHtml(String(top.y))})</span></div>
            <div class="text-[11px] text-stonewarm truncate">${escapeHtml(top.full)}</div>
          </div>
        </button>
      `;
    }).join("");

    grid.innerHTML = cards || `<div class="col-span-full text-xs text-stonewarm py-4 text-center">No matching countries found.</div>`;
    grid.querySelectorAll(".global-c-card").forEach(btn => {
      btn.addEventListener("click", () => {
        state.compareCountry = btn.dataset.iso;
        document.getElementById("res-country-switch").value = state.compareCountry;
        state.lastReport.compareCountry = state.compareCountry;
        state.lastReport.matches = state.lastReport.eligible
          ? matchParties(state.lastReport.theta6, state.lastReport.se6, state.compareCountry, state.salienceWeights, 5, false, "ALL", state.lastReport.covPost6 || null)
          : [];
        renderResults();
        showToast(`Showing party matches for ${DATA.iso2_names[state.compareCountry] || state.compareCountry}`);
      });
    });
  }

  function computeFriendComparison(r, fp) {
    const tr = t();
    const fSe = fp.se6 || [0.45, 0.45, 0.45, 0.45, 0.45, 0.45];
    const covA = r.covPost6 || Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => (i === j ? r.se6[i] * r.se6[i] : 0)));
    const covB = fp.covPost6 || Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => (i === j ? fSe[i] * fSe[i] : 0)));
    const sigTot = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => covA[i][j] + covB[i][j]));
    const delta = CORE_DIMS.map((_, i) => r.theta6[i] - fp.theta6[i]);
    const invSig = invertMatrix(sigTot, 1e-6);
    let d2M = 0;
    for (let i = 0; i < 6; i++) {
      let s = 0;
      for (let j = 0; j < 6; j++) s += invSig[i][j] * delta[j];
      d2M += delta[i] * s;
    }
    d2M = Math.max(0, d2M);
    const tauF = 2.15;
    const simPct = Math.round(100 * Math.exp(-(d2M / 6) / (2 * tauF * tauF)));
    const varD2 = 4 * d2M + 12;
    const seD2 = Math.sqrt(Math.max(varD2, 1e-12)) / 6;
    const lo90 = Math.round(100 * Math.exp(-Math.max(0, (d2M / 6) + 1.64485 * seD2) / (2 * tauF * tauF)));
    const hi90 = Math.round(100 * Math.exp(-Math.max(0, (d2M / 6) - 1.64485 * seD2) / (2 * tauF * tauF)));
    const axisGaps = CORE_DIMS.map((d, i) => ({
      d,
      name: tr.dims[d].name,
      gap: Math.abs(delta[i]),
      stdGap: Math.abs(delta[i]) / Math.sqrt(Math.max(sigTot[i][i], 1e-6)),
    })).sort((a, b) => a.stdGap - b.stdGap);
    return {
      simPct, lo90, hi90,
      strongestShared: axisGaps[0],
      sharpestDisagreement: axisGaps[5],
    };
  }

  function renderRadarSvg(targetEl, r, topParty, friendProfile) {
    if (!targetEl) return;
    const tr = t();
    const topPartyC6Excl = Boolean(topParty && topParty.c6p);
    const userVals = r.theta6.map(v => Number(Math.max(0, Math.min(100, 50 + 14.2857 * v)).toFixed(1)));
    const partyVals = topParty ? topParty.v.map(v => (typeof v === "number" && Number.isFinite(v)) ? Number(Math.max(0, Math.min(100, 50 + 14.2857 * v)).toFixed(1)) : 50) : null;
    const friendVals = friendProfile ? friendProfile.theta6.map(v => Number(Math.max(0, Math.min(100, 50 + 14.2857 * v)).toFixed(1))) : null;
    const partyShort = topParty ? (topParty.p.length > 14 ? topParty.p.slice(0, 13) + "…" : topParty.p) : "";
    const partyLbl = topParty ? `#1: ${partyShort}${topPartyC6Excl ? " (5-ax)" : ""}` : "";

    const radarLabels = CORE_DIMS.map(d => tr.dims[d].name);
    const cx = 230, cy = 128, R = 74;
    const pt = (idx, pct) => {
      const ang = (-Math.PI / 2) + (idx * 2 * Math.PI / 6);
      const rad = (pct / 100) * R;
      return [cx + rad * Math.cos(ang), cy + rad * Math.sin(ang)];
    };
    const polyPts = vals => vals.map((v, i) => pt(i, v).map(n => n.toFixed(1)).join(",")).join(" ");
    const darkRad = isDarkTheme();
    const radGrid = darkRad ? "#7E7970" : "#948E84";
    const radLbl = darkRad ? "#E7E5E0" : "#44403C";
    const radUserStroke = darkRad ? "#FAF8F5" : "#141413";
    const radUserFill = darkRad ? "rgba(250,248,245,0.16)" : "rgba(20,20,19,0.10)";
    const radPartyStroke = darkRad ? "#F59E0B" : "#B45309";
    const radPartyFill = darkRad ? "rgba(245,158,11,0.14)" : "rgba(180,83,9,0.10)";
    const radFriendStroke = darkRad ? "#2DD4BF" : "#0F766E";
    const radFriendFill = darkRad ? "rgba(45,212,191,0.18)" : "rgba(15,118,110,0.14)";
    const radLegMuted = darkRad ? "#C4BFB6" : "#6B6860";

    let rings = "";
    [25, 50, 75, 100].forEach(lv => {
      rings += `<polygon points="${polyPts([lv,lv,lv,lv,lv,lv])}" fill="none" stroke="${radGrid}" stroke-width="1"/>`;
    });
    let spokes = "", lblSvg = "";
    for (let i = 0; i < 6; i++) {
      const [x2, y2] = pt(i, 100);
      spokes += `<line x1="${cx}" y1="${cy}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${radGrid}" stroke-width="1"/>`;
      const [lx, ly] = pt(i, 125);
      const anchor = Math.abs(lx - cx) < 10 ? "middle" : (lx > cx ? "start" : "end");
      lblSvg += `<text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" text-anchor="${anchor}" font-size="10.5" font-weight="600" fill="${radLbl}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif">${escapeHtml(radarLabels[i])}</text>`;
    }

    let partyPoly = "";
    if (partyVals) {
      if (topPartyC6Excl) {
        const pts5 = [0, 1, 2, 3, 4].map(i => pt(i, partyVals[i]).map(n => n.toFixed(1)).join(",")).join(" ");
        const dots5 = [0, 1, 2, 3, 4].map(i => {
          const [px, py] = pt(i, partyVals[i]);
          return `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.6" fill="${radPartyStroke}"/>`;
        }).join("");
        partyPoly = `<polyline points="${pts5}" fill="none" stroke="${radPartyStroke}" stroke-width="2" stroke-dasharray="4 4"/>${dots5}`;
      } else {
        partyPoly = `<polygon points="${polyPts(partyVals)}" fill="${radPartyFill}" stroke="${radPartyStroke}" stroke-width="2" stroke-dasharray="4 4"/>`;
      }
    }

    let friendPoly = "";
    if (friendVals) {
      const fDots = friendVals.map((v, i) => {
        const [fx, fy] = pt(i, v);
        return `<circle cx="${fx.toFixed(1)}" cy="${fy.toFixed(1)}" r="2.8" fill="${radFriendStroke}"/>`;
      }).join("");
      friendPoly = `<polygon data-series="friend" points="${polyPts(friendVals)}" fill="${radFriendFill}" stroke="${radFriendStroke}" stroke-width="2.2" stroke-dasharray="6 2"/>${fDots}`;
    }

    const userDots = userVals.map((v, i) => {
      const [x, y] = pt(i, v);
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" fill="${radUserStroke}"/>`;
    }).join("");

    const legendItems = [
      { lbl: "Your Profile", fill: radUserFill, stroke: radUserStroke, dash: "" },
    ];
    const has3Series = Boolean(partyVals && friendVals);
    if (partyVals) {
      const shortPartyLbl = has3Series && partyLbl.length > 16 ? (partyLbl.slice(0, 15).trimEnd() + "…") : partyLbl;
      legendItems.push({ lbl: shortPartyLbl, fill: radPartyFill, stroke: radPartyStroke, dash: "3 2" });
    }
    if (friendVals) legendItems.push({ lbl: "Friend's Profile", fill: radFriendFill, stroke: radFriendStroke, dash: "5 2" });

    const itemSpacing = has3Series ? 142 : 135;
    const totalW = legendItems.length * itemSpacing - 18;
    const startX = Math.max(8, Math.round((460 - totalW) / 2));
    const legFont = has3Series ? "9.5" : "10";
    const legendHtml = `<g transform="translate(${startX}, 262)">` + legendItems.map((it, idx) => {
      const ox = idx * itemSpacing;
      return `<rect x="${ox}" y="0" width="12" height="8" rx="2" fill="${it.fill}" stroke="${it.stroke}" stroke-width="1.5"${it.dash ? ` stroke-dasharray="${it.dash}"` : ""}/>` +
        `<text x="${ox + 16}" y="7.5" font-size="${legFont}" font-weight="600" fill="${idx === 0 ? radUserStroke : radLegMuted}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif">${escapeHtml(it.lbl)}</text>`;
    }).join("") + `</g>`;

    const srDesc = CORE_DIMS.map((d, i) => {
      const th = r.theta6[i];
      return `${tr.dims[d].name}: ${Math.round(userVals[i])}% (${th >= 0 ? "+" : ""}${th.toFixed(2)})`;
    }).join("; ") +
      (partyVals && partyLbl ? `. Compared with ${partyLbl}.` : ".") +
      (friendVals ? " Includes friend profile overlay." : "");
    targetEl.innerHTML = `<svg viewBox="0 0 460 286" class="w-full h-full max-h-[288px]" role="img" aria-label="6-Axis Radar Chart">
      <desc>${escapeHtml(srDesc)}</desc>
      ${rings}${spokes}${partyPoly}${friendPoly}
      <polygon points="${polyPts(userVals)}" fill="${radUserFill}" stroke="${radUserStroke}" stroke-width="2"/>
      ${userDots}${lblSvg}${legendHtml}
    </svg>`;
  }

  function renderSalienceSliders() {
    const container = document.getElementById("res-salience-sliders");
    if (!container) return;
    const tr = t();
    container.innerHTML = CORE_DIMS.map((d, i) => {
      const w = state.salienceWeights[i];
      return `
        <div class="p-3 rounded-xl bg-alabaster/50 border border-hairline space-y-1.5">
          <div class="flex items-center justify-between gap-2 text-xs">
            <label for="sal-slider-${d}" class="font-bold text-ink">${escapeHtml(tr.dims[d].name)}</label>
            <span id="sal-val-${d}" class="font-mono font-bold text-ink bg-white border border-hairline px-2 py-0.5 rounded-full">${w.toFixed(2)}&times;</span>
          </div>
          <input id="sal-slider-${d}" data-dim-idx="${i}" type="range" min="0.25" max="3.0" step="0.25" value="${w}" class="sal-slider" aria-label="${escapeHtml(tr.dims[d].name)} priority weight" aria-describedby="sal-val-${d}" />
        </div>
      `;
    }).join("");

    let _salRaf = null;
    container.querySelectorAll(".sal-slider").forEach(inp => {
      inp.addEventListener("input", () => {
        const idx = Number(inp.dataset.dimIdx);
        const val = Number(inp.value);
        state.salienceWeights[idx] = val;
        const badge = document.getElementById(`sal-val-${CORE_DIMS[idx]}`);
        if (badge) badge.innerHTML = `${val.toFixed(2)}&times;`;
        if (state.lastReport) {
          state.lastReport.salienceWeights = [...state.salienceWeights];
          if (_salRaf !== null) cancelAnimationFrame(_salRaf);
          _salRaf = requestAnimationFrame(() => {
            _salRaf = null;
            renderResults({ skipSliders: true });
          });
        }
      });
    });
  }

  function renderScoreBreakdown(r) {
    const body = document.getElementById("res-score-breakdown-body");
    if (!body) return;
    const tr = t();
    const { obs } = extractCoreObs(state.responses);
    if (obs.length === 0) {
      body.innerHTML = `<p class="text-xs text-stonewarm">Item-level score breakdown is available for live or imported sessions (share links contain only aggregate 6-axis coordinates).</p>`;
      return;
    }
    body.innerHTML = `<div class="grid grid-cols-1 md:grid-cols-2 gap-4">` + CORE_DIMS.map((d, dIdx) => {
      const dl = tr.dims[d];
      const dimObs = obs.filter(o => o.dIdx === dIdx).map(o => {
        const it = ITEMS_BY_ID[o.id];
        const etaLin = o.a * r.theta6[dIdx] + o.sJ * (r.etaAcq || 0);
        const { probs, dLogp } = grmProbsDerivs(etaLin, o.a, o.b);
        let fisher = 0;
        for (let k = 0; k < 5; k++) fisher += probs[k] * (o.a * dLogp[k]) * (o.a * dLogp[k]);
        const signedPull = o.a * o.pol * (o.yRaw - 3);
        const leverage = Math.abs(signedPull) * Math.sqrt(Math.max(fisher, 0.05));
        const isFC = it && it.type === "bipolar_forced_choice_5pt";
        const ansLabel = (isFC ? tr.fcLabels : tr.agreeLabels)[o.yRaw - 1] || String(o.yRaw);
        const poleText = signedPull > 0.01 ? `Pulled toward ${dl.right}` : (signedPull < -0.01 ? `Pulled toward ${dl.left}` : "Balanced / Neutral");
        const promptText = it ? (it.prompt || `${it.sa} vs. ${it.sb}`) : o.id;
        return { id: o.id, promptText, ansLabel, poleText, signedPull, leverage };
      }).sort((a, b) => b.leverage - a.leverage).slice(0, 3);

      const rowsHtml = dimObs.length
        ? dimObs.map(item => `
            <li class="p-2.5 rounded-lg bg-white border border-hairline space-y-1">
              <div class="text-xs text-ink leading-snug">&ldquo;${escapeHtml(item.promptText)}&rdquo;</div>
              <div class="flex flex-wrap items-center justify-between gap-1.5 text-[11px]">
                <span class="font-semibold text-stonewarm">Answer: <span class="text-ink">${escapeHtml(item.ansLabel)}</span></span>
                <span class="font-mono font-semibold text-ink bg-alabaster px-2 py-0.5 rounded-full border border-hairline">${escapeHtml(item.poleText)}</span>
              </div>
            </li>
          `).join("")
        : `<li class="text-xs text-stonewarm italic">No scored items on this axis.</li>`;

      return `
        <div class="p-4 rounded-xl bg-alabaster/40 border border-hairline space-y-2.5">
          <div class="flex items-center justify-between">
            <h3 class="text-xs font-bold uppercase tracking-wider text-ink">${d}: ${escapeHtml(dl.name)}</h3>
            <span class="text-[11px] font-mono text-stonewarm">Top ${dimObs.length}</span>
          </div>
          <ul class="space-y-2">${rowsHtml}</ul>
        </div>
      `;
    }).join("") + `</div>`;
  }

  function applyDynamicBarStyles(root) {
    if (!root || typeof root.querySelectorAll !== "function") return;
    root.querySelectorAll("[data-w]").forEach(el => { el.style.width = el.dataset.w; });
    root.querySelectorAll("[data-l]").forEach(el => { el.style.left = el.dataset.l; });
    root.querySelectorAll("[data-bg]").forEach(el => { el.style.backgroundColor = el.dataset.bg; });
  }

  function renderResults(opts = {}) {
    const r = state.lastReport;
    if (!r) return;
    const tr = t();
    const arch = classifyArchetype(r.theta6, r.covPost6 || null, state.salienceWeights);

    document.getElementById("res-archetype-title").textContent = arch.name;
    const hybEl = document.getElementById("res-archetype-hybrid");
    if (hybEl) {
      if (arch.hybrid) {
        hybEl.textContent = `with ${arch.hybrid.name} lean (${arch.hybrid.pct}%)`;
        hybEl.classList.remove("hidden");
      } else {
        hybEl.textContent = "";
        hybEl.classList.add("hidden");
      }
    }
    document.getElementById("res-archetype-summary").textContent = arch.blurb;
    const shareEl = document.getElementById("res-archetype-share");
    if (shareEl) {
      if (typeof arch.empiricalShare === "number") {
        shareEl.textContent = arch.isBalanced
          ? `~${arch.empiricalShare.toFixed(1)}% of global survey respondents fall in this center zone`
          : `~${arch.empiricalShare.toFixed(1)}% of global survey respondents cluster closest here (16-way partition)`;
        shareEl.classList.remove("hidden");
      } else {
        shareEl.classList.add("hidden");
      }
    }
    const skipNote = r.skippedCount > 0 ? ` · ${r.skippedCount} skipped` : "";
    document.getElementById("res-subtitle").textContent =
      `${DATA.iso2_names[r.compareCountry] || r.compareCountry} · ${r.totalObs} Qs${skipNote}`;
    document.getElementById("res-prior-badge").textContent = `${r.region} Survey Benchmark`;

    // Shared Profile & Friend Compare
    const sharedBanner = document.getElementById("res-shared-banner");
    const friendCard = document.getElementById("res-friend-compare");
    if (state.viewingShared) {
      sharedBanner.classList.remove("hidden");
      friendCard.classList.add("hidden");
    } else {
      sharedBanner.classList.add("hidden");
      const friendOverlayPanel = document.getElementById("res-friend-overlay-panel");
      if (state.friendProfile) {
        const fc = computeFriendComparison(r, state.friendProfile);
        document.getElementById("res-friend-pct").textContent = `${fc.simPct}% (90% CI ${fc.lo90}–${fc.hi90}%)`;
        document.getElementById("res-friend-summary").textContent = `You (${arch.name}) vs. Friend (${state.friendProfile.archetype})`;
        document.getElementById("res-friend-detail").textContent = `Strongest shared axis: ${fc.strongestShared.name} · Sharpest disagreement: ${fc.sharpestDisagreement.name}`;
        friendCard.classList.remove("hidden");
        if (friendOverlayPanel) {
          friendOverlayPanel.classList.remove("hidden");
          const fm = document.getElementById("friend-metrics-panel");
          if (fm) {
            fm.innerHTML = `
              <div class="p-3.5 rounded-xl bg-teal-50 border border-teal-300 text-teal-900 flex items-center justify-between gap-3">
                <div>
                  <div class="text-[11px] font-bold uppercase tracking-wider">6D Alignment</div>
                  <div class="text-xs mt-0.5">You (${escapeHtml(arch.name)}) vs. Friend (${escapeHtml(state.friendProfile.archetype)})</div>
                </div>
                <div class="font-editorial text-2xl font-bold shrink-0">${fc.simPct}%</div>
              </div>
              <div class="p-3 rounded-xl bg-alabaster border border-hairline text-xs space-y-1.5">
                <div><span class="font-bold text-ink">Strongest Shared Axis:</span> <span class="text-stonewarm">${escapeHtml(fc.strongestShared.name)}</span></div>
                <div><span class="font-bold text-ink">Sharpest Disagreement Axis:</span> <span class="text-stonewarm">${escapeHtml(fc.sharpestDisagreement.name)}</span></div>
                <div class="text-[11px] text-stonewarm">90% EIV Confidence Range: ${fc.lo90}%&ndash;${fc.hi90}%</div>
              </div>
            `;
          }
        }
      } else {
        friendCard.classList.add("hidden");
        if (friendOverlayPanel) friendOverlayPanel.classList.add("hidden");
      }
    }

    // Eligibility / Hygiene Banner
    const banner = document.getElementById("res-banner");
    if (!r.eligible) {
      banner.className = "rounded-xl p-4 border text-xs sm:text-sm bg-amber-50 border-amber-300 text-amber-950";
      banner.textContent = `Answer at least 18 questions across 4+ dimensions to unlock full political party matching (currently ${r.totalObs} scored).`;
      banner.classList.remove("hidden");
    } else if (r.hygiene.status === "FLAGGED_INVALID_OR_GAMING") {
      banner.className = "rounded-xl p-4 border text-xs sm:text-sm bg-rose-50 border-rose-300 text-rose-950 font-medium";
      banner.textContent = `Response Quality Notice: Unusual answering pattern detected (${r.hygiene.flags.join(", ")}). Open the Statistical Report below for details.`;
      banner.classList.remove("hidden");
    } else if (r.hygiene.status === "CAUTION_REVIEW") {
      banner.className = "rounded-xl p-4 border text-xs sm:text-sm bg-amber-50 border-amber-300 text-amber-950 font-medium";
      banner.textContent = `Response Quality Caution: A mild answering-pattern signal was detected (${r.hygiene.flags.join(", ")}). Your party matches remain shown below; open the Statistical Report for details.`;
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    // Populate Empirical Percentile Region Selector
    const pctSel = document.getElementById("res-percentile-region");
    const activePctRegion = (state.percentileRegion === "AUTO")
      ? (DATA.percentiles && DATA.percentiles.q && DATA.percentiles.q[r.region] ? r.region : "Global")
      : state.percentileRegion;
    if (pctSel && DATA.percentiles && DATA.percentiles.q) {
      const regKeys = Object.keys(DATA.percentiles.q);
      const autoLbl = `Your Region (${DATA.percentiles.q[r.region] ? r.region : "Global"})`;
      const desiredVal = state.percentileRegion === "AUTO" ? "AUTO" : activePctRegion;
      pctSel.innerHTML = `<option value="AUTO">${escapeHtml(autoLbl)}</option>` +
        regKeys.map(rk => `<option value="${escapeHtml(rk)}">${escapeHtml(rk)}</option>`).join("");
      pctSel.value = desiredVal;
    }

    // Salience Pills (only non-1.0 weights)
    const nonEqSal = CORE_DIMS.map((d, i) => ({ d, w: state.salienceWeights[i] })).filter(x => Math.abs(x.w - 1.0) > 0.01);
    document.getElementById("res-salience-pills").innerHTML = nonEqSal.length
      ? nonEqSal.map(x => `<span class="px-2.5 py-0.5 rounded-full bg-alabaster border border-hairline text-ink font-semibold">${escapeHtml(tr.dims[x.d].name)} (${x.w.toFixed(2)}&times;)</span>`).join("")
      : ``;

    // Render Issue Priority Sliders (unless currently dragging)
    if (!opts.skipSliders) renderSalienceSliders();

    // 6 Dual-Color Tug-of-War Bars + Empirical Regional Percentiles
    document.getElementById("res-tug-bars").innerHTML = CORE_DIMS.map((d, i) => {
      const th = r.theta6[i];
      const rightPct = Math.max(2, Math.min(98, Math.round(50 + 14.2857 * th)));
      const leftPct = 100 - rightPct;
      const theme = AXIS_THEMES[d];
      const dl = tr.dims[d];
      const stance = stanceLabel(rightPct, dl.left, dl.right);
      const w = state.salienceWeights[i];
      const isWeighted = Math.abs(w - 1.0) > 0.01;
      const emp = computeEmpiricalPercentile(th, activePctRegion, i);
      let pctLineHtml = "";
      if (emp) {
        const isRight = th >= 0;
        const dirPct = isRight ? emp.pct : (100 - emp.pct);
        const poleLbl = isRight ? dl.right : dl.left;
        const regLbl = emp.region === "Global" ? "Global respondents" : `respondents in ${emp.region}`;
        const fbNote = emp.isFallback ? ' <span class="italic text-stonewarm">(parametric N(0,1) benchmark)</span>' : "";
        pctLineHtml = `<div class="text-[11px] text-stonewarm">More <span class="font-semibold text-ink">${escapeHtml(poleLbl)}</span> than <span class="font-mono font-bold text-ink">${dirPct}%</span> of ${escapeHtml(regLbl)}${fbNote}</div>`;
      }
      return `
        <div class="space-y-2 pb-1">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <span class="text-[11px] font-bold uppercase tracking-wider text-stonewarm">${escapeHtml(dl.name)}${isWeighted ? ` &middot; ${w.toFixed(2)}&times;` : ""}</span>
            <span class="inline-block text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-alabaster border border-hairline text-ink">${escapeHtml(stance)}${w > 1.01 ? " ★" : ""}</span>
          </div>
          <div class="relative h-6 w-full rounded-lg overflow-hidden flex bg-stone-100">
            <div data-w="${leftPct}%" data-bg="${theme.leftColor}" class="h-full flex items-center justify-start pl-2.5 text-[11px] font-mono font-bold text-white transition-all duration-500">${leftPct >= 16 ? leftPct + "%" : ""}</div>
            <div data-w="${rightPct}%" data-bg="${theme.rightColor}" class="h-full flex items-center justify-end pr-2.5 text-[11px] font-mono font-bold text-white transition-all duration-500">${rightPct >= 16 ? rightPct + "%" : ""}</div>
            <div class="absolute left-1/2 top-0 bottom-0 w-0.5 bg-white/80"></div>
          </div>
          <div class="flex items-start justify-between gap-3 text-xs sm:text-sm leading-snug">
            <div class="font-semibold text-ink min-w-0">${escapeHtml(dl.left)} <span class="font-mono text-stonewarm font-medium">${leftPct}%</span></div>
            <div class="font-semibold text-ink text-right min-w-0"><span class="font-mono text-stonewarm font-medium">${rightPct}%</span> ${escapeHtml(dl.right)}</div>
          </div>
          ${pctLineHtml}
        </div>
      `;
    }).join("");

    // Extended Party View Opt-In Bar (shown only for countries with supplemental ideological poles)
    const extBar = document.getElementById("res-extended-bar");
    const extChk = document.getElementById("chk-extended-parties");
    const extList = SUPPLEMENTAL_PARTIES[r.compareCountry] || [];
    if (extList.length > 0 && r.eligible) {
      const cName = DATA.iso2_names[r.compareCountry] || r.compareCountry;
      document.getElementById("lbl-extended-toggle").textContent =
        `Show ${cName} Extended Party View (+${extList.length} supplemental poles)`;
      extChk.checked = state.extendedView;
      const hasRegional = extList.some(s => s.scope === "Regional");
      document.getElementById("res-extended-scope-wrap").classList.toggle("hidden", !(state.extendedView && hasRegional));
      extBar.classList.remove("hidden");
    } else {
      extBar.classList.add("hidden");
    }

    // Compute active local matches (empirical-only by default, or extended when opted in)
    const activeMatches = r.eligible
      ? matchParties(r.theta6, r.se6, r.compareCountry, state.salienceWeights, state.extendedView ? 8 : 5, state.extendedView, state.extendedScope, r.covPost6 || null)
      : [];
    const topScore = activeMatches.length > 0 ? Math.max(1, activeMatches[0].matchPct) : 100;
    const isFlagged = r.hygiene && r.hygiene.status === "FLAGGED_INVALID_OR_GAMING";

    // Party Matches
    const pList = document.getElementById("res-party-list");
    if (!r.eligible) {
      pList.innerHTML = `<div class="p-4 rounded-xl bg-alabaster border border-hairline text-xs text-stonewarm">Complete at least 18 questions to unlock party matches.</div>`;
    } else if (isFlagged && !state.showFlaggedMatches) {
      pList.innerHTML = `<div class="p-4 rounded-xl bg-rose-50 border border-rose-300 text-xs text-rose-950 flex flex-wrap items-center justify-between gap-3"><span>Party matches are hidden because response quality checks flagged an unusual answering pattern (${escapeHtml(r.hygiene.flags.join(", "))}).</span><button id="btn-show-flagged-matches" type="button" class="px-3 py-1.5 rounded-lg bg-ink text-white text-xs font-semibold hover:bg-stone-800">Show matches anyway</button></div>`;
      const showBtn = document.getElementById("btn-show-flagged-matches");
      if (showBtn) showBtn.addEventListener("click", () => { state.showFlaggedMatches = true; renderResults(); });
    } else if (activeMatches.length === 0) {
      pList.innerHTML = `<div class="p-4 rounded-xl bg-alabaster border border-hairline text-xs text-stonewarm">No calibrated parties found for this country.</div>`;
    } else {
      pList.innerHTML = activeMatches.map((m, idx) => {
        const relFit = Math.min(100, Math.round((m.matchPct / topScore) * 100));
        const why = explainPartyMatch(r.theta6, m.v, Boolean(m.c6p), r.se6, m.se, state.salienceWeights);
        const agreeTxt = why.agreements.map(a => escapeHtml(a.name)).join(", ");
        const gapTxt = `${why.biggestGap.name} (you lean ${why.biggestGap.userDir})`;
        const badgeHtml = idx === 0
          ? `<span class="font-mono text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-ink text-white">#1 Best Match</span>`
          : `<span class="font-mono text-[11px] font-bold px-2 py-0.5 rounded-full bg-stone-100 text-stonewarm">#${idx + 1}</span>`;
        const ftLabel = m.ft === "LEGACY_2015_2019" ? `Legacy ${m.y}` : (m.ft === "MEDIUM_2020" ? `Survey ${m.y}` : `${m.y}`);
        const supBadge = m.sup
          ? `<span class="text-[10px] font-bold px-2 py-0.5 rounded-full bg-amber-50 border border-amber-300 text-amber-950">Supplemental Estimate${m.scope ? " &middot; " + escapeHtml(m.scope) : ""}</span>`
          : (() => {
              let badgeTitle = "";
              if (m.c5p && !m.c6p && m.c6src === "GPS-2019-bridge") {
                badgeTitle = ' title="V-Party v2 + GPS 2019: Full 6-axis match. C5 (Social Order) is Ridge-projected from CHES; C6 (Climate &amp; Growth) is empirically bridged from Global Party Survey 2019 with propagated uncertainty."';
              } else if (m.c5p && m.c6p) {
                badgeTitle = ' title="V-Party v2: C5 (Social Order) is Ridge-projected from CHES with wider uncertainty; C6 (Climate &amp; Growth) is excluded from distance (5-axis match)."';
              } else if (m.c6p) {
                badgeTitle = ' title="5-axis match: C6 (Climate &amp; Growth) is excluded from distance."';
              }
              return `<span class="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-alabaster border border-hairline text-stonewarm"${badgeTitle}>${escapeHtml(ftLabel)}${m.c6p ? " &middot; 5-axis (C6 n/a)" : ""}${m.c5p ? " &middot; C5 proj." : ""}</span>`;
            })();
        return `
        <div class="p-4 rounded-xl border ${idx === 0 ? "border-ink bg-alabaster/70" : "border-hairline bg-white"} space-y-2.5">
          <div class="flex items-start justify-between gap-3">
            <div class="min-w-0 space-y-1">
              <div class="flex items-center gap-2 flex-wrap">
                ${badgeHtml}
                <span class="font-bold text-sm sm:text-base text-ink">${escapeHtml(m.p)}</span>
                ${supBadge}
              </div>
              <div class="text-xs text-stonewarm leading-snug">${escapeHtml(m.full)}</div>
              <div class="text-[11px] text-stonewarm">${escapeHtml(m.src)} &middot; ${escapeHtml(String(m.y))} &middot; 90% CI: ${m.lo90.toFixed(0)}%&ndash;${m.hi90.toFixed(0)}%</div>
            </div>
            <div class="text-right shrink-0">
              <div class="font-editorial text-2xl font-bold text-ink leading-tight">${m.matchPct.toFixed(0)}%</div>
              <div class="text-[10px] font-mono font-semibold text-stonewarm whitespace-nowrap">Rel. Fit ${relFit}%</div>
            </div>
          </div>
          <div class="w-full bg-stone-200/70 h-1.5 rounded-full overflow-hidden">
            <div class="h-1.5 rounded-full ${idx === 0 ? "bg-ink" : "bg-stone-500"}" data-w="${Math.min(100, m.matchPct)}%"></div>
          </div>
          <div class="pt-1.5 border-t border-hairline text-[11px] leading-relaxed text-stonewarm">
            <strong class="text-ink">Closest on:</strong> ${agreeTxt} &middot; <strong class="text-ink">Biggest clash:</strong> ${escapeHtml(gapTxt)}
          </div>
        </div>
      `;
      }).join("");
    }

    // Global Explorer
    renderGlobalExplorer();

    // Bonus Insights (Tier-3: Foreign Policy M6, Borders M7, Partisan Warmth M1, Frontier M5)
    const t3 = document.getElementById("res-tier3-panel");
    let t3Html = "";
    const renderBonusBar = (title, leftLbl, rightLbl, rightPct, leftCol, rightCol) => {
      const leftPct = 100 - rightPct;
      const stance = stanceLabel(rightPct, leftLbl, rightLbl);
      return `
        <div class="p-3.5 rounded-xl bg-alabaster border border-hairline space-y-2">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <span class="text-[11px] font-bold uppercase tracking-wider text-stonewarm">${escapeHtml(title)}</span>
            <span class="inline-block text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-white border border-hairline text-ink">${escapeHtml(stance)}</span>
          </div>
          <div class="relative h-5 w-full rounded-lg overflow-hidden flex bg-stone-100">
            <div data-w="${leftPct}%" data-bg="${leftCol}" class="h-full flex items-center justify-start pl-2 text-[10px] font-mono font-bold text-white">${leftPct >= 18 ? leftPct + "%" : ""}</div>
            <div data-w="${rightPct}%" data-bg="${rightCol}" class="h-full flex items-center justify-end pr-2 text-[10px] font-mono font-bold text-white">${rightPct >= 18 ? rightPct + "%" : ""}</div>
            <div class="absolute left-1/2 top-0 bottom-0 w-0.5 bg-white/80"></div>
          </div>
          <div class="flex items-start justify-between gap-3 text-xs leading-snug">
            <span class="font-semibold text-ink">${escapeHtml(leftLbl)} <span class="font-mono text-stonewarm">${leftPct}%</span></span>
            <span class="font-semibold text-ink text-right"><span class="font-mono text-stonewarm">${rightPct}%</span> ${escapeHtml(rightLbl)}</span>
          </div>
        </div>`;
    };
    if (r.tier3.m6) {
      t3Html += renderBonusBar("Foreign Policy & Geopolitics (Bonus)", "Strategic Non-Alignment", "Multilateral Integration", r.tier3.m6.pct, "#B45309", "#1D4ED8");
    }
    if (r.tier3.m7) {
      t3Html += renderBonusBar("Borders & Migration (Bonus)", "Restrictive Borders", "Open Mobility & Asylum", r.tier3.m7.pct, "#475569", "#0F766E");
    }
    if (r.tier3.m1.status === "SCORED") {
      t3Html += `<div class="p-3.5 rounded-xl bg-alabaster border border-hairline flex items-center justify-between"><span class="font-semibold text-ink">Partisan Warmth Gap (In-Party vs. Out-Party)</span><span class="font-mono font-bold text-ink">${r.tier3.m1.gap} / 10</span></div>`;
    } else if (r.tier3.m1.status === "EXEMPT_NON_PARTISAN") {
      t3Html += `<div class="p-3.5 rounded-xl bg-alabaster border border-hairline text-xs text-stonewarm">Non-partisan respondent &mdash; affective polarization warmth items exempted.</div>`;
    }
    const M5_TOPIC_LABELS = {
      "M5-01": "AI in Public Benefits (Human Review vs. Automation)",
      "M5-02": "Election Deepfakes (Strict Rules vs. Open Expression)",
      "M5-03": "Aging Population Care (Public Support vs. Private)",
      "M5-04": "Carbon Border Tariffs (Climate Rules vs. Lower Prices)",
    };
    if (r.tier3.m5.length) {
      t3Html += `<div class="space-y-1.5 pt-1"><div class="text-[11px] font-bold uppercase tracking-wider text-stonewarm">Frontier Policy Positions</div>${r.tier3.m5.map(m => `<div class="flex justify-between items-center gap-3 py-1 border-b border-hairline last:border-0"><span class="text-ink">${escapeHtml(M5_TOPIC_LABELS[m.id] || m.high)}</span><span class="font-mono font-bold text-ink shrink-0">${m.score}/100</span></div>`).join("")}</div>`;
    }
    t3.innerHTML = t3Html;
    document.getElementById("res-tier3-card").classList.toggle("hidden", !t3Html);

    // Score Breakdown Transparency Drawer (Upgrade #6)
    renderScoreBreakdown(r);

    // Advanced Panel & Friend Overlay 6D Radar (Upgrade #5)
    const topParty = (isFlagged && !state.showFlaggedMatches) ? null : (activeMatches[0] || r.matches[0] || null);
    const friendForRadar = (!state.viewingShared && state.friendProfile) ? state.friendProfile : null;
    renderRadarSvg(document.getElementById("radar-chart"), r, topParty, friendForRadar);
    if (friendForRadar) {
      renderRadarSvg(document.getElementById("friend-radar-chart"), r, null, friendForRadar);
    }

    // Advanced Panel: 6D Latent Estimates
    document.getElementById("res-axes-grid").innerHTML = CORE_DIMS.map((d, i) => {
      const th = r.theta6[i], se = r.se6[i];
      const pct = Math.max(0, Math.min(100, 50 + 14.2857 * th));
      const loPct = Math.max(0, Math.min(100, 50 + 14.2857 * (th - 1.64485 * se)));
      const hiPct = Math.max(0, Math.min(100, 50 + 14.2857 * (th + 1.64485 * se)));
      return `
        <div class="p-3.5 rounded-xl border border-hairline bg-alabaster/40 space-y-2">
          <div class="flex items-center justify-between text-xs">
            <span class="font-bold text-ink">${d}: ${escapeHtml(tr.dims[d].name)}</span>
            <span class="font-mono font-bold text-ink">&theta;=${th >= 0 ? "+" : ""}${th.toFixed(2)} &plusmn;${se.toFixed(2)}</span>
          </div>
          <div class="relative h-2 bg-stone-200 rounded-full overflow-hidden">
            <div class="absolute top-0 h-2 bg-stone-400/50" data-l="${loPct}%" data-w="${Math.max(2, hiPct - loPct)}%"></div>
            <div class="absolute top-0 w-2 h-2 rounded-full bg-ink -ml-1" data-l="${pct}%"></div>
          </div>
          <div class="flex justify-between text-[11px] text-stonewarm">
            <span>${escapeHtml(tr.dims[d].left)}</span>
            <span>${escapeHtml(tr.dims[d].right)}</span>
          </div>
        </div>
      `;
    }).join("");

    // Advanced Panel: Hygiene Telemetry
    const hPill = document.getElementById("res-hygiene-pill");
    hPill.textContent = r.hygiene.status;
    hPill.className = "text-[11px] font-bold px-2.5 py-1 rounded-full " + (
      r.hygiene.status === "CLEAN" ? "bg-emerald-100 text-emerald-900" :
      r.hygiene.status === "SHARED_SNAPSHOT" ? "bg-stone-100 text-ink border border-hairline" :
      r.hygiene.status === "CAUTION_REVIEW" ? "bg-amber-100 text-amber-900" : "bg-rose-100 text-rose-900"
    );
    document.getElementById("res-hygiene-metrics").innerHTML = [
      { k: "Acquiescence η", v: `${r.etaAcq >= 0 ? "+" : ""}${r.etaAcq.toFixed(2)} ±${r.seEta.toFixed(2)}` },
      { k: "Snijders lz*", v: r.hygiene.lzStar !== null && r.hygiene.lzStar !== undefined ? r.hygiene.lzStar.toFixed(2) : "N/A" },
      { k: "Drasgow lz", v: r.hygiene.lzDrasgow !== null ? r.hygiene.lzDrasgow.toFixed(2) : "N/A" },
      { k: "Odd-Even r", v: r.hygiene.oddEvenR !== null ? r.hygiene.oddEvenR.toFixed(2) : "N/A" },
      { k: "Max Straightline", v: `${r.hygiene.longstring}` },
      { k: "Antonym Gap", v: r.hygiene.antonymMismatch !== null ? r.hygiene.antonymMismatch.toFixed(2) : "N/A" },
    ].map(m => `<div class="p-2.5 rounded-lg bg-white border border-hairline"><div class="text-[11px] text-stonewarm">${m.k}</div><div class="font-mono font-bold text-ink mt-0.5">${m.v}</div></div>`).join("");
    document.getElementById("res-hygiene-flags").textContent = r.hygiene.flags.length
      ? `Triggered flags: ${r.hygiene.flags.join(" · ")}`
      : (r.hygiene.status === "SHARED_SNAPSHOT" ? "Shared URL snapshot (individual item responses are not encoded in #r= links)." : "All 10 response-quality checks passed cleanly.");
    applyDynamicBarStyles(document.getElementById("view-results"));
  }

  // ==================== ZERO-STORAGE EDITORIAL DARK MODE ====================
  const _darkMq = (typeof window.matchMedia === "function") ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  let _forcePrintLight = false;
  function isDarkTheme() {
    if (_forcePrintLight) return false;
    const docEl = document.documentElement;
    const attr = (docEl && typeof docEl.getAttribute === "function") ? docEl.getAttribute("data-theme") : null;
    if (attr === "dark") return true;
    if (attr === "light") return false;
    return Boolean(_darkMq && _darkMq.matches);
  }
  function syncThemeUi() {
    const dark = isDarkTheme();
    const btn = document.getElementById("btn-theme-toggle");
    const moon = document.getElementById("icon-theme-moon");
    const sun = document.getElementById("icon-theme-sun");
    if (btn) btn.setAttribute("aria-pressed", dark ? "true" : "false");
    if (moon) moon.classList.toggle("hidden", dark);
    if (sun) sun.classList.toggle("hidden", !dark);
    document.querySelectorAll('meta[name="theme-color"]').forEach(tc => tc.setAttribute("content", dark ? "#141413" : "#FAF8F5"));
  }
  function populatePrintMeta() {
    const pm = document.getElementById("print-meta-right");
    if (pm) {
      const cname = DATA.iso2_names[state.compareCountry || state.country] || state.compareCountry || state.country;
      const dStr = new Date().toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
      pm.textContent = `${cname} · ${dStr} · politicalaxis.pages.dev`;
    }
  }
  if (typeof window.addEventListener === "function") {
    window.addEventListener("beforeprint", () => {
      populatePrintMeta();
      if (isDarkTheme()) {
        _forcePrintLight = true;
        if (state.lastReport) renderResults();
      }
    });
    window.addEventListener("afterprint", () => {
      if (_forcePrintLight) {
        _forcePrintLight = false;
        if (state.lastReport) renderResults();
      }
    });
  }
  const _themeBtn = document.getElementById("btn-theme-toggle");
  if (_themeBtn) {
    _themeBtn.addEventListener("click", () => {
      if (document.documentElement && typeof document.documentElement.setAttribute === "function") {
        document.documentElement.setAttribute("data-theme", isDarkTheme() ? "light" : "dark");
      }
      syncThemeUi();
      if (state.lastReport) renderResults();
    });
  }
  if (_darkMq && typeof _darkMq.addEventListener === "function") {
    _darkMq.addEventListener("change", () => {
      const docEl = document.documentElement;
      if (!docEl || typeof docEl.getAttribute !== "function" || !docEl.getAttribute("data-theme")) {
        syncThemeUi();
        if (state.lastReport) renderResults();
      }
    });
  }
  syncThemeUi();

  // ==================== SHARE LINK & RETINA PNG CARD ====================
  function bytesToBase64Url(bytes) {
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }
  function base64UrlToBytes(b64u) {
    let b64 = b64u.replace(/-/g, "+").replace(/_/g, "/");
    while (b64.length % 4) b64 += "=";
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function isSymmetricPsd6(M) {
    if (!Array.isArray(M) || M.length !== 6) return false;
    for (let i = 0; i < 6; i++) {
      if (!Array.isArray(M[i]) || M[i].length !== 6) return false;
      for (let j = i + 1; j < 6; j++) {
        if (!Number.isFinite(M[i][j]) || !Number.isFinite(M[j][i]) || Math.abs(M[i][j] - M[j][i]) > 1e-6) return false;
      }
    }
    const L = Array.from({ length: 6 }, () => new Float64Array(6));
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = M[i][j];
        for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
        if (i === j) {
          if (!Number.isFinite(sum) || sum <= 1e-9) return false;
          L[i][j] = Math.sqrt(sum);
        } else {
          L[i][j] = sum / L[j][j];
        }
      }
    }
    return true;
  }

  function encodeShareHash(report) {
    // v7.2.0 high-precision 60/63-byte binary struct (0xC0 header -> 80/84 Base64URL chars)
    // Eliminates archetype boundary quantization flips (theta6 0.000125 SD, se6/rij 0.0001)
    const hCode = report.hygiene && report.hygiene.status === "FLAGGED_INVALID_OR_GAMING" ? 2
      : (report.hygiene && report.hygiene.status === "CAUTION_REVIEW" ? 1 : 0);
    const hasCov = Boolean(report.covPost6 && Array.isArray(report.covPost6) && report.covPost6.length === 6);
    const sw = Array.isArray(report.salienceWeights) && report.salienceWeights.length === 6
      ? report.salienceWeights
      : (Array.isArray(state.salienceWeights) && state.salienceWeights.length === 6 ? state.salienceWeights : [1, 1, 1, 1, 1, 1]);
    const hasCustomSal = sw.some(w => Math.abs(Number(w) - 1.0) > 0.01);
    const buf = new Uint8Array(hasCustomSal ? 63 : 60);
    const dv = new DataView(buf.buffer);
    buf[0] = 0xC0 | ((hCode & 3) << 2) | (hasCov ? 2 : 0) | (hasCustomSal ? 1 : 0);
    const cc = String(report.compareCountry || report.country || "US").toUpperCase().padEnd(2, "X");
    buf[1] = cc.charCodeAt(0) & 0x7F;
    buf[2] = cc.charCodeAt(1) & 0x7F;
    buf[3] = Math.max(0, Math.min(96, Math.round(report.totalObs || 0)));
    let salMask = 0;
    (report.salience || []).forEach(d => { const idx = DIM_IDX[d]; if (idx >= 0) salMask |= (1 << idx); });
    buf[4] = salMask;
    dv.setInt8(5, Math.max(-120, Math.min(120, Math.round((report.etaAcq || 0) * 40))));
    for (let i = 0; i < 6; i++) {
      const th = Math.max(-3.5, Math.min(3.5, Number(report.theta6[i]) || 0));
      dv.setInt16(6 + i * 2, Math.round(th * 8000), false);
    }
    for (let i = 0; i < 6; i++) {
      const rawSe = Number(report.se6[i]);
      const se = Math.max(0.15, Math.min(1.5, Number.isFinite(rawSe) ? rawSe : 0.45));
      dv.setUint16(18 + i * 2, Math.round(se * 10000), false);
    }
    if (hasCov) {
      let k = 0;
      for (let i = 0; i < 6; i++) {
        for (let j = i + 1; j < 6; j++) {
          const si = Math.max(0.15, Math.min(1.5, Number.isFinite(Number(report.se6[i])) ? Number(report.se6[i]) : 0.45));
          const sj = Math.max(0.15, Math.min(1.5, Number.isFinite(Number(report.se6[j])) ? Number(report.se6[j]) : 0.45));
          const denom = Math.max(1e-6, si * sj);
          const rij = Math.max(-0.99, Math.min(0.99, (Number(report.covPost6[i][j]) || 0) / denom));
          dv.setInt16(30 + k * 2, Math.round(rij * 10000), false);
          k++;
        }
      }
    }
    if (hasCustomSal) {
      for (let pair = 0; pair < 3; pair++) {
        const wA = Math.max(0.25, Math.min(3.0, Number(sw[pair * 2]) || 1.0));
        const wB = Math.max(0.25, Math.min(3.0, Number(sw[pair * 2 + 1]) || 1.0));
        const nA = Math.max(0, Math.min(11, Math.round((wA - 0.25) / 0.25)));
        const nB = Math.max(0, Math.min(11, Math.round((wB - 0.25) / 0.25)));
        buf[60 + pair] = ((nA & 0x0F) << 4) | (nB & 0x0F);
      }
    }
    return "#r=" + bytesToBase64Url(buf);
  }

  function decodeShareHash(hashStr) {
    if (!hashStr || typeof hashStr !== "string") return null;
    let raw = hashStr.trim();
    const idx = raw.indexOf("#r=");
    if (idx >= 0) raw = raw.slice(idx + 3);
    else if (raw.startsWith("r=")) raw = raw.slice(2);
    else if (raw.startsWith("#")) raw = raw.slice(1);
    if (!raw) return null;
    try {
      const rawBytes = base64UrlToBytes(raw);
      let theta6, se6, covPost6 = null, cCode, sal, salienceWeights = null, totalObs, hCode, etaAcq;
      const isV2_60 = rawBytes.length === 60 && (rawBytes[0] & 0xF0) === 0xC0 && !(rawBytes[0] & 1);
      const isV2_63 = rawBytes.length === 63 && (rawBytes[0] & 0xF0) === 0xC0 && Boolean(rawBytes[0] & 1);
      const isBinary39 = rawBytes.length === 39 && (rawBytes[0] & 0xF0) === 0x80 && !(rawBytes[0] & 1);
      const isBinary42 = rawBytes.length === 42 && (rawBytes[0] & 0xF0) === 0x80 && Boolean(rawBytes[0] & 1);
      if (isV2_60 || isV2_63) {
        const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
        hCode = (rawBytes[0] >> 2) & 3;
        const hasCov = Boolean(rawBytes[0] & 2);
        const rawCC = String.fromCharCode(rawBytes[1], rawBytes[2]).toUpperCase();
        cCode = PARTIES_BY_COUNTRY[rawCC] ? rawCC : detectDefaultCountry();
        totalObs = Math.max(0, Math.min(96, rawBytes[3]));
        sal = CORE_DIMS.filter((_, i) => Boolean(rawBytes[4] & (1 << i))).slice(0, 3);
        etaAcq = Math.max(-3, Math.min(3, dv.getInt8(5) / 40));
        theta6 = Array.from({ length: 6 }, (_, i) => Math.max(-3.5, Math.min(3.5, dv.getInt16(6 + i * 2, false) / 8000)));
        se6 = Array.from({ length: 6 }, (_, i) => Math.max(0.15, Math.min(1.5, dv.getUint16(18 + i * 2, false) / 10000)));
        if (hasCov) {
          const cand = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => (i === j ? se6[i] * se6[i] : 0)));
          let k = 0;
          for (let i = 0; i < 6; i++) {
            for (let j = i + 1; j < 6; j++) {
              const rij = Math.max(-0.99, Math.min(0.99, dv.getInt16(30 + k * 2, false) / 10000));
              const c = rij * se6[i] * se6[j];
              cand[i][j] = c;
              cand[j][i] = c;
              k++;
            }
          }
          if (isSymmetricPsd6(cand)) covPost6 = cand;
        }
        if (isV2_63) {
          salienceWeights = [];
          for (let pair = 0; pair < 3; pair++) {
            const b = rawBytes[60 + pair];
            const nA = Math.max(0, Math.min(11, (b >> 4) & 0x0F));
            const nB = Math.max(0, Math.min(11, b & 0x0F));
            salienceWeights.push(0.25 + nA * 0.25, 0.25 + nB * 0.25);
          }
        }
      } else if (isBinary39 || isBinary42) {
        const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength);
        hCode = (rawBytes[0] >> 2) & 3;
        const hasCov = Boolean(rawBytes[0] & 2);
        const rawCC = String.fromCharCode(rawBytes[1], rawBytes[2]).toUpperCase();
        cCode = PARTIES_BY_COUNTRY[rawCC] ? rawCC : detectDefaultCountry();
        totalObs = Math.max(0, Math.min(96, rawBytes[3]));
        sal = CORE_DIMS.filter((_, i) => Boolean(rawBytes[4] & (1 << i))).slice(0, 3);
        etaAcq = Math.max(-3, Math.min(3, dv.getInt8(5) / 40));
        theta6 = Array.from({ length: 6 }, (_, i) => Math.max(-3.5, Math.min(3.5, dv.getInt16(6 + i * 2, false) / 1000)));
        se6 = Array.from({ length: 6 }, (_, i) => Math.max(0.15, Math.min(1.5, 0.15 + rawBytes[18 + i] * 0.0055)));
        if (hasCov) {
          const cand = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => (i === j ? se6[i] * se6[i] : 0)));
          let k = 0;
          for (let i = 0; i < 6; i++) {
            for (let j = i + 1; j < 6; j++) {
              const rij = Math.max(-0.99, Math.min(0.99, dv.getInt8(24 + k) / 100));
              const c = rij * se6[i] * se6[j];
              cand[i][j] = c;
              cand[j][i] = c;
              k++;
            }
          }
          if (isSymmetricPsd6(cand)) covPost6 = cand;
        }
        if (isBinary42) {
          salienceWeights = [];
          for (let pair = 0; pair < 3; pair++) {
            const b = rawBytes[39 + pair];
            const nA = Math.max(0, Math.min(11, (b >> 4) & 0x0F));
            const nB = Math.max(0, Math.min(11, b & 0x0F));
            salienceWeights.push(0.25 + nA * 0.25, 0.25 + nB * 0.25);
          }
        }
      } else {
        const parsed = JSON.parse(new TextDecoder().decode(rawBytes));
        if (!parsed || !Array.isArray(parsed.t) || parsed.t.length !== 6) return null;
        theta6 = parsed.t.map(v => Math.max(-3.5, Math.min(3.5, Number(v) || 0)));
        se6 = (Array.isArray(parsed.s) && parsed.s.length === 6) ? parsed.s.map(v => Math.max(0.15, Math.min(1.5, Number(v) || 0.45))) : [0.45, 0.45, 0.45, 0.45, 0.45, 0.45];
        cCode = (typeof parsed.c === "string" && PARTIES_BY_COUNTRY[parsed.c.toUpperCase()]) ? parsed.c.toUpperCase() : detectDefaultCountry();
        sal = Array.isArray(parsed.sal) ? [...new Set(parsed.sal.filter(d => CORE_DIMS.includes(d)))].slice(0, 3) : [];
        totalObs = (typeof parsed.n === "number" && isFinite(parsed.n)) ? Math.max(0, Math.min(96, Math.round(parsed.n))) : 36;
        hCode = Number(parsed.h) || 0;
        etaAcq = (typeof parsed.acq === "number" && isFinite(parsed.acq)) ? Math.max(-3, Math.min(3, parsed.acq)) : 0;
      }
      const arch = classifyArchetype(theta6, covPost6, salienceWeights);
      return { theta6, se6, covPost6, country: cCode, salience: sal, salienceWeights, totalObs, hCode, etaAcq, archetype: arch.name };
    } catch (e) {
      return null;
    }
  }

  function tryLoadSharedHash(opts = {}) {
    const h = window.location.hash || "";
    if (!h.startsWith("#r=")) return false;
    const dec = decodeShareHash(h);
    if (!dec) return false;
    const hStatus = dec.hCode === 2 ? "FLAGGED_INVALID_OR_GAMING" : (dec.hCode === 1 ? "CAUTION_REVIEW" : "SHARED_SNAPSHOT");
    const hFlags = dec.hCode === 2 ? ["SHARED_FLAGGED_SESSION"] : (dec.hCode === 1 ? ["SHARED_CAUTION_SESSION"] : []);
    const pr = resolvePrior(dec.country);
    state.country = dec.country;
    state.compareCountry = dec.country;
    state.salience = dec.salience;
    if (Array.isArray(dec.salienceWeights) && dec.salienceWeights.length === 6) {
      state.salienceWeights = [...dec.salienceWeights];
    } else {
      syncSalienceWeightsFromTop3();
    }
    state.percentileRegion = "AUTO";
    const matches = matchParties(dec.theta6, dec.se6, dec.country, state.salienceWeights, 5, false, "ALL", dec.covPost6);
    state.viewingShared = true;
    state.showFlaggedMatches = false;
    state.friendProfile = { theta6: dec.theta6, se6: dec.se6, covPost6: dec.covPost6, country: dec.country, archetype: dec.archetype };
    state.lastReport = {
      version: DATA.version, country: dec.country, compareCountry: dec.country,
      region: pr.region, priorSource: pr.source, totalObs: dec.totalObs, skippedCount: 0, eligible: dec.totalObs >= 18,
      theta6: dec.theta6, se6: dec.se6, covPost6: dec.covPost6, etaAcq: dec.etaAcq, seEta: 0.65,
      salience: dec.salience, salienceWeights: [...state.salienceWeights],
      hygiene: { status: hStatus, lzStar: null, lzDrasgow: null, longstring: 0, altRatio: 0, oscRatio: 0, oddEvenR: null, withinMad: null, antonymMismatch: null, offscaleRate: 0, flags: hFlags },
      matches, tier3: { m1: { status: "NOT_ADMINISTERED" }, m5: [], m6: null, m7: null },
    };
    document.getElementById("setup-country").value = dec.country;
    document.getElementById("res-country-switch").value = dec.country;
    updateCountryMeta();
    renderResults();
    setView("results", opts);
    return true;
  }

  async function downloadShareCardPng() {
    const r = state.lastReport;
    if (!r) return;
    if (document.fonts && document.fonts.ready) { try { await document.fonts.ready; } catch (_) {} }
    const tr = t();
    const arch = classifyArchetype(r.theta6, r.covPost6 || null, state.salienceWeights);
    const W = 1080, H = 1350;
    const cv = document.createElement("canvas");
    cv.width = W; cv.height = H;
    const ctx = cv.getContext("2d");
    if (!ctx) { showToast("Unable to export PNG card in this browser."); return; }

    ctx.fillStyle = "#141413";
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = "rgba(250,248,245,0.14)";
    ctx.lineWidth = 2;
    ctx.strokeRect(42, 42, W - 84, H - 84);

    ctx.fillStyle = "#A8A29E";
    ctx.font = "700 22px system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    ctx.fillText("POLITICAL ALIGNMENT COMPASS  •  6-AXIS PROFILE", 84, 114);

    const fitText = (str, maxW) => {
      if (ctx.measureText(str).width <= maxW) return str;
      let out = str;
      while (out.length > 1 && ctx.measureText(out + "\u2026").width > maxW) out = out.slice(0, -1);
      return out.trimEnd() + "\u2026";
    };

    ctx.fillStyle = "#FAF8F5";
    ctx.font = "600 60px 'Iowan Old Style', 'Palatino Linotype', Palatino, Georgia, serif";
    ctx.fillText(fitText(arch.name, W - 168), 84, 198);

    const cName = DATA.iso2_names[r.compareCountry] || r.compareCountry;
    const isFlaggedHidden = r.hygiene && r.hygiene.status === "FLAGGED_INVALID_OR_GAMING" && !state.showFlaggedMatches;
    const pngMatches = (r.eligible && !isFlaggedHidden)
      ? matchParties(r.theta6, r.se6, r.compareCountry, state.salienceWeights, state.extendedView ? 8 : 5, state.extendedView, state.extendedScope, r.covPost6 || null)
      : [];
    ctx.fillStyle = "#D6D3CD";
    ctx.font = "600 25px system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    const topP = pngMatches[0];
    ctx.fillText(fitText(topP ? `${cName}  •  Top Match: ${topP.p} (${topP.matchPct.toFixed(0)}%)` : cName, W - 168), 84, 248);

    ctx.fillStyle = "rgba(250,248,245,0.14)";
    ctx.fillRect(84, 282, W - 168, 2);

    let y = 328;
    CORE_DIMS.forEach((d, i) => {
      const th = r.theta6[i];
      const rightPct = Math.max(2, Math.min(98, Math.round(50 + 14.2857 * th)));
      const leftPct = 100 - rightPct;
      const theme = AXIS_THEMES[d];
      const dl = tr.dims[d];
      const stance = stanceLabel(rightPct, dl.left, dl.right);

      // Eyebrow line: axis name + stance
      ctx.fillStyle = "#D6D3CD";
      ctx.font = "600 18px system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(fitText(`${dl.name.toUpperCase()}  •  ${stance}`, W - 168), 84, y);

      // Pole labels on their own clean line with measured ellipsis truncation
      const py = y + 28;
      ctx.fillStyle = "#FAF8F5";
      ctx.font = "700 22px system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(fitText(`${dl.left} ${leftPct}%`, (W - 188) / 2), 84, py);
      ctx.textAlign = "right";
      ctx.fillText(fitText(`${rightPct}% ${dl.right}`, (W - 188) / 2), W - 84, py);

      const bx = 84, by = py + 14, bw = W - 168, bh = 38;
      const leftW = Math.round(bw * (leftPct / 100));
      ctx.fillStyle = theme.leftColor;
      ctx.fillRect(bx, by, leftW, bh);
      ctx.fillStyle = theme.rightColor;
      ctx.fillRect(bx + leftW, by, bw - leftW, bh);
      ctx.fillStyle = "rgba(250,248,245,0.75)";
      ctx.fillRect(bx + bw / 2 - 1.5, by - 4, 3, bh + 8);
      y += 134;
    });

    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(250,248,245,0.06)";
    ctx.fillRect(84, 1140, W - 168, 96);
    ctx.fillStyle = "#D6D3CD";
    ctx.font = "700 19px system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    ctx.fillText(fitText(`TOP MATCHES IN ${cName.toUpperCase()}`, W - 216), 108, 1176);
    ctx.fillStyle = "#FAF8F5";
    ctx.font = "700 23px system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    const partyStr = isFlaggedHidden
      ? "Party matches hidden (response quality notice)"
      : (pngMatches.length
        ? pngMatches.slice(0, 3).map((m, idx) => `${idx + 1}. ${m.p} (${m.matchPct.toFixed(0)}%)`).join("   ·   ")
        : "Complete 18+ questions to unlock party matches");
    ctx.fillText(fitText(partyStr, W - 216), 108, 1216);

    ctx.fillStyle = "#A8A29E";
    ctx.font = "500 19px system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    ctx.fillText("politicalaxis.pages.dev  •  16 Archetypes  •  805 Parties  •  144 Countries", 84, 1288);

    const fname = `political_compass_${arch.name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}.png`;
    try {
      if (typeof cv.toBlob === "function") {
        cv.toBlob(async blob => {
          if (!blob) { showToast("Unable to export PNG card in this browser."); return; }
          try {
            const blobUrl = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.download = fname;
            link.href = blobUrl;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
            setTimeout(() => URL.revokeObjectURL(blobUrl), 15000);
            showToast("Shareable PNG card downloaded!");
          } catch (dlErr) {
            try {
              const file = new File([blob], fname, { type: "image/png" });
              if (navigator.canShare && navigator.canShare({ files: [file] }) && navigator.share) {
                await navigator.share({ files: [file], title: `Political Alignment Compass — ${arch.name}` });
                return;
              }
            } catch (shErr) { if (shErr && shErr.name === "AbortError") return; }
            showToast("Unable to export PNG card in this browser.");
          }
        }, "image/png");
      } else {
        const link = document.createElement("a");
        link.download = fname;
        link.href = cv.toDataURL("image/png");
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        showToast("Shareable PNG card downloaded!");
      }
    } catch (err) {
      showToast("Unable to export PNG card in this browser.");
    }
  }

  // ==================== INSTANT DEMO PERSONAS ====================
  function synthesizeResponses(targetTheta, acq = 0, gaming = false) {
    const resp = {};
    const coreItems = DATA.items.filter(it => it.tier === "Tier 1 Core");
    coreItems.forEach((it, idx) => {
      if (gaming) { resp[it.id] = idx % 2 === 0 ? 1 : 5; return; }
      const dIdx = DIM_IDX[it.dim];
      const sJ = it.type === "bipolar_agree_5pt" ? it.pol : 0;
      const eta = it.a * targetTheta[dIdx] + sJ * acq;
      const { probs } = grmProbsDerivs(eta, it.a, it.b);
      let bestK = 2, bestP = -1;
      for (let k = 0; k < 5; k++) if (probs[k] > bestP) { bestP = probs[k]; bestK = k; }
      resp[it.id] = it.pol === 1 ? (bestK + 1) : (5 - bestK);
    });
    return resp;
  }

  function runPersona(key) {
    state.viewingShared = false;
    const presets = {
      IN_NAT: { c: "IN", th: [-0.95, -1.25, -0.75, 0.15, 0.90, -1.20], acq: 0.1, sal: ["C2", "C5", "C6"], gaming: false },
      DE_GRN: { c: "DE", th: [0.95, 1.35, 1.25, -0.45, -0.75, 1.65], acq: -0.1, sal: ["C6", "C2", "C3"], gaming: false },
      BR_SOC: { c: "BR", th: [1.35, 1.20, 0.65, 0.45, -0.60, 1.05], acq: 0.1, sal: ["C1", "C2", "C4"], gaming: false },
      US_GAMING: { c: "US", th: [0, 0, 0, 0, 0, 0], acq: 0, sal: ["C1", "C2", "C3"], gaming: true },
    };
    const p = presets[key];
    state.friendProfile = null;
    state._comparingFriend = false;
    state.showFlaggedMatches = false;
    state.answerOrder = [];
    state.country = p.c;
    state.compareCountry = p.c;
    state.salience = [...p.sal];
    state.responses = synthesizeResponses(p.th, p.acq, p.gaming);
    document.getElementById("setup-country").value = p.c;
    updateCountryMeta();
    finalizeAndShowResults();
    showToast(`Loaded sample profile (${DATA.iso2_names[p.c] || p.c})`);
  }

  // ==================== METHODOLOGY TABLE ====================
  function renderMethodology() {
    document.getElementById("method-bench-body").innerHTML = Object.entries(DATA.cat_benchmark).map(([len, m]) => `
      <tr>
        <td class="py-2.5 pr-4 font-bold">${len} Qs</td>
        <td class="py-2.5 px-3">${m.mean_rmse_6d.toFixed(3)}</td>
        <td class="py-2.5 px-3 font-bold">${m.mean_r_6d.toFixed(3)}</td>
        <td class="py-2.5 px-3">${m.mean_posterior_se_6d.toFixed(3)}</td>
        <td class="py-2.5 px-3">${m.ars_eta_recovery_r.toFixed(3)}</td>
        <td class="py-2.5 px-3">${(m.party_top1_accuracy * 100).toFixed(1)}%</td>
        <td class="py-2.5 pl-3 font-bold">${(m.party_true_top1_in_pred_top3 * 100).toFixed(1)}%</td>
      </tr>
    `).join("");
  }

  // ==================== EVENT WIRING ====================
  document.getElementById("brand-home").addEventListener("click", () => setView("setup"));
  document.getElementById("nav-setup").addEventListener("click", () => setView("setup"));
  document.getElementById("nav-quiz").addEventListener("click", () => {
    if (state.queue.length === 0) startCat(); else setView("quiz");
  });
  document.getElementById("nav-results").addEventListener("click", () => {
    if (!state.lastReport) showToast("Take the assessment or try a sample profile first.");
    else setView("results");
  });
  document.getElementById("nav-method").addEventListener("click", () => setView("method"));

  document.getElementById("setup-country").addEventListener("change", updateCountryMeta);
  const _lenBtns = Array.from(document.querySelectorAll(".len-seg"));
  _lenBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => updateLengthSegmented(btn.dataset.len));
    btn.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowDown") {
        ev.preventDefault();
        const nxt = _lenBtns[(idx + 1) % _lenBtns.length];
        updateLengthSegmented(nxt.dataset.len);
        if (typeof nxt.focus === "function") nxt.focus();
      } else if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
        ev.preventDefault();
        const prv = _lenBtns[(idx - 1 + _lenBtns.length) % _lenBtns.length];
        updateLengthSegmented(prv.dataset.len);
        if (typeof prv.focus === "function") prv.focus();
      }
    });
  });
  document.getElementById("btn-start-cat").addEventListener("click", () => startCat(state._comparingFriend));
  document.querySelectorAll(".persona-btn").forEach(btn => btn.addEventListener("click", () => runPersona(btn.dataset.persona)));

  document.getElementById("btn-quiz-prev").addEventListener("click", () => {
    clearTimeout(state._advTimer);
    if (state.cursor > 0) { state.cursor--; renderQuizStep(); }
  });
  document.getElementById("btn-quiz-next").addEventListener("click", () => {
    clearTimeout(state._advTimer);
    state.cursor++;
    renderQuizStep();
  });
  document.getElementById("btn-quiz-finish-early").addEventListener("click", () => {
    clearTimeout(state._advTimer);
    finalizeAndShowResults();
  });

    document.getElementById("chk-extended-parties").addEventListener("change", (e) => {
      state.extendedView = e.target.checked;
      if (state.lastReport) renderResults();
    });
    document.querySelectorAll(".ext-scope-btn").forEach(btn => btn.addEventListener("click", () => {
      state.extendedScope = btn.dataset.scope;
      document.querySelectorAll(".ext-scope-btn").forEach(b => {
        const active = b.dataset.scope === state.extendedScope;
        b.setAttribute("aria-pressed", active ? "true" : "false");
        b.className = active
          ? "ext-scope-btn px-2.5 py-1 rounded-full font-semibold bg-ink text-white"
          : "ext-scope-btn px-2.5 py-1 rounded-full font-semibold bg-white border border-hairline text-stonewarm hover:text-ink";
      });
      if (state.lastReport) renderResults();
    }));
    document.getElementById("res-country-switch").addEventListener("change", (e) => {
    state.compareCountry = e.target.value;
    if (state.lastReport) {
      state.lastReport.compareCountry = state.compareCountry;
      state.lastReport.matches = state.lastReport.eligible
        ? matchParties(state.lastReport.theta6, state.lastReport.se6, state.compareCountry, state.salienceWeights, 5, false, "ALL", state.lastReport.covPost6 || null)
        : [];
      renderResults();
    }
  });

  document.getElementById("res-percentile-region").addEventListener("change", (e) => {
    state.percentileRegion = e.target.value;
    if (state.lastReport) renderResults({ skipSliders: true });
  });

  document.getElementById("btn-salience-reset").addEventListener("click", () => {
    state.salience = [];
    state.salienceWeights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    if (state.lastReport) {
      state.lastReport.salience = [];
      state.lastReport.salienceWeights = [...state.salienceWeights];
      renderResults();
    }
    showToast("Issue weights reset to equal (1.0×).");
  });

  document.getElementById("btn-friend-compare").addEventListener("click", () => {
    const inp = document.getElementById("friend-hash-input");
    const raw = inp ? inp.value.trim() : "";
    if (!raw) { showToast("Paste a friend's share URL or #r= hash first."); return; }
    const dec = decodeShareHash(raw);
    if (!dec) { showToast("Could not decode that share link — please check the #r=... hash."); return; }
    state.viewingShared = false;
    state.friendProfile = { theta6: dec.theta6, se6: dec.se6, covPost6: dec.covPost6, country: dec.country, archetype: dec.archetype };
    if (state.lastReport) renderResults({ skipSliders: true });
    showToast(`Comparing with Friend (${dec.archetype}) locally on your device!`);
  });

  document.getElementById("btn-friend-clear").addEventListener("click", () => {
    const inp = document.getElementById("friend-hash-input");
    if (inp) inp.value = "";
    state.friendProfile = null;
    if (state.lastReport) renderResults({ skipSliders: true });
    showToast("Cleared friend comparison.");
  });

  function selectMapRegion(reg) {
    state.globalRegion = (state.globalRegion === reg) ? "ALL" : reg;
    state.globalSearch = "";
    document.getElementById("global-country-search").value = "";
    renderGlobalExplorer();
  }
  document.querySelectorAll("#world-region-svg .map-region").forEach(path => {
    path.setAttribute("tabindex", "0");
    path.setAttribute("role", "button");
    path.setAttribute("aria-pressed", "false");
    path.setAttribute("aria-label", `Filter region: ${path.dataset.reg}`);
    path.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); selectMapRegion(path.dataset.reg); } });
    path.addEventListener("click", () => selectMapRegion(path.dataset.reg));
  });

  let _searchDebounce = null;
  document.getElementById("global-country-search").addEventListener("input", (e) => {
    const val = e.target.value;
    clearTimeout(_searchDebounce);
    _searchDebounce = setTimeout(() => {
      state.globalSearch = val;
      renderGlobalExplorer();
    }, 120);
  });

  document.getElementById("btn-retake").addEventListener("click", () => setView("setup"));
  document.getElementById("btn-compare-take-quiz").addEventListener("click", () => {
    state._comparingFriend = true;
    state.viewingShared = false;
    setView("setup");
  });

  document.getElementById("btn-download-card").addEventListener("click", downloadShareCardPng);
  document.getElementById("btn-print-pdf").addEventListener("click", () => {
    populatePrintMeta();
    if (typeof window.print === "function") window.print();
  });
  document.getElementById("btn-copy-link").addEventListener("click", async () => {
    if (!state.lastReport) return;
    const hash = encodeShareHash(state.lastReport);
    const base = (window.location.origin && window.location.origin !== "null") ? (window.location.origin + window.location.pathname) : window.location.href.split("#")[0];
    const url = base + hash;
    const arch = classifyArchetype(state.lastReport.theta6, state.lastReport.covPost6 || null, state.salienceWeights);
    if (navigator.share) {
      try {
        await navigator.share({ title: `My Political Archetype: ${arch.name}`, text: `I got ${arch.name} on the 6-Axis Political Compass. Compare your views with mine:`, url });
        return;
      } catch (e) { if (e && e.name === "AbortError") return; /* fall through to clipboard */ }
    }
    try {
      await navigator.clipboard.writeText(url);
      showToast("Share link copied! Note: #r= links encode your 6-axis coordinates in the URL.");
    } catch (e) {
      if (typeof window.prompt === "function") {
        window.prompt("Copy your shareable result link (encodes your 6-axis coordinates in the URL):", url);
      } else {
        showToast("Clipboard unavailable — please allow clipboard access to copy your share link.");
      }
    }
  });

  document.getElementById("btn-toggle-advanced").addEventListener("click", () => {
    const panel = document.getElementById("res-advanced-panel");
    const chev = document.getElementById("advanced-chevron");
    const hidden = panel.classList.toggle("hidden");
    document.getElementById("btn-toggle-advanced").setAttribute("aria-expanded", String(!hidden));
    chev.innerHTML = hidden ? "Show &darr;" : "Hide &uarr;";
        });

  document.getElementById("btn-export-json").addEventListener("click", () => {
    if (!state.lastReport) return;
    const payload = { exported_at: new Date().toISOString(), answerOrder: state.answerOrder, responses: state.responses, report: state.lastReport };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const blobUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = blobUrl;
    a.download = `gml_pai_session_${state.lastReport.country}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
    showToast("Exported session JSON report.");
  });

  document.getElementById("input-import-json").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) {
      showToast("File too large (maximum 2 MB for saved JSON sessions).");
      e.target.value = "";
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(reader.result);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Invalid root");
        const resp = (parsed.responses !== undefined) ? parsed.responses : parsed;
        if (!resp || typeof resp !== "object" || Array.isArray(resp)) throw new Error("Invalid responses");
        state.viewingShared = false;
        state.friendProfile = null;
        state.showFlaggedMatches = false;
        const safeResp = {};
        for (const [k, v] of Object.entries(resp)) {
          if (k === "__proto__" || k === "constructor" || k === "prototype") continue;
          if (!Object.prototype.hasOwnProperty.call(ITEMS_BY_ID, k) && k !== "M1-SCREEN") continue;
          const num = Number(v);
          if (!Number.isFinite(num)) continue;
          if (k === "M1-SCREEN") {
            if (num === 1 || num === 2 || num === 99) safeResp[k] = num;
          } else if (ITEMS_BY_ID[k].type === "warmth_bar_0_10_segmented") {
            if ((Number.isInteger(num) && num >= 0 && num <= 10) || OFFSCALE.has(num)) safeResp[k] = num;
          } else {
            if ((Number.isInteger(num) && num >= 1 && num <= 5) || OFFSCALE.has(num)) safeResp[k] = num;
          }
        }
        state.responses = safeResp;
        const rawOrder = Array.isArray(parsed.answerOrder) ? parsed.answerOrder : Object.keys(safeResp);
        state.answerOrder = rawOrder.filter(k => typeof k === "string" && Object.prototype.hasOwnProperty.call(safeResp, k));
        let countryWarning = "";
        if (parsed.report && typeof parsed.report.country === "string") {
          const cCode = parsed.report.country.toUpperCase();
          if (PARTIES_BY_COUNTRY[cCode]) {
            state.country = cCode;
            state.compareCountry = cCode;
            document.getElementById("setup-country").value = cCode;
            updateCountryMeta();
          } else {
            countryWarning = ` (unknown country '${cCode}', kept ${state.country})`;
          }
        }
        if (parsed.report && Array.isArray(parsed.report.salience)) {
          state.salience = [...new Set(parsed.report.salience.filter(d => CORE_DIMS.includes(d)))].slice(0, 3);
        } else {
          state.salience = [];
        }
        finalizeAndShowResults();
        showToast("Loaded saved session and scored live." + countryWarning);
      } catch (err) {
        showToast("Invalid session JSON file.");
      } finally {
        e.target.value = "";
      }
    };
    reader.onerror = () => {
      showToast("Could not read the selected file.");
      e.target.value = "";
    };
    reader.readAsText(file);
  });

  const chkShortcutsEl = document.getElementById("chk-shortcuts");
  if (chkShortcutsEl) {
    state.shortcutsEnabled = Boolean(chkShortcutsEl.checked);
    chkShortcutsEl.addEventListener("change", (e) => {
      state.shortcutsEnabled = Boolean(e.target.checked);
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented) return;
    if (state.view !== "quiz") return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = (document.activeElement && document.activeElement.tagName) || "";
    if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
    if (tag === "BUTTON" && e.key === "Enter") return;
    if (state.shortcutsEnabled) {
      if (["1", "2"].includes(e.key)) {
        const m1Btn = document.querySelector(`#quiz-card button[data-m1s="${e.key}"]`);
        if (m1Btn) { m1Btn.click(); return; }
      }
      const warmthBtns = document.querySelectorAll('#quiz-card button[data-v="10"]');
      if (warmthBtns.length > 0) {
        const mapped = (e.key === "t" || e.key === "T" || e.key === "+") ? "10" : (/^[0-9]$/.test(e.key) ? e.key : null);
        if (mapped !== null) {
          const btn = document.querySelector(`#quiz-card button[data-v="${mapped}"]`);
          if (btn) { btn.click(); return; }
        }
      } else if (["1", "2", "3", "4", "5"].includes(e.key)) {
        const btn = document.querySelector(`#quiz-card button[data-val="${e.key}"]`);
        if (btn) { btn.click(); return; }
      }
    }
    if (e.key === "Enter" || e.key === "ArrowRight") {
      const nxt = document.getElementById("btn-quiz-next");
      if (nxt && !nxt.disabled) nxt.click();
    } else if (e.key === "Backspace" || e.key === "ArrowLeft") {
      const prv = document.getElementById("btn-quiz-prev");
      if (prv && !prv.disabled) prv.click();
    }
  });

  window.addEventListener("beforeunload", (e) => {
    if (state.view === "quiz" && Object.keys(state.responses).length > 0) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  window.addEventListener("popstate", (ev) => {
    const target = (ev.state && ev.state.view) || (window.location.hash.startsWith("#r=") ? "results" : "setup");
    if (target === "results" && window.location.hash.startsWith("#r=")) {
      if (tryLoadSharedHash({ fromHistory: true })) return;
    }
    if (target === "results" && !state.lastReport) {
      setView("setup", { fromHistory: true });
    } else if (["setup", "quiz", "results", "method"].includes(target)) {
      setView(target, { fromHistory: true });
    }
  });
  window.addEventListener("hashchange", () => {
    if (window.location.hash.startsWith("#r=")) {
      tryLoadSharedHash({ fromHistory: true });
    }
  });

  populateCountries();
  renderMethodology();
  if (!tryLoadSharedHash() && typeof history !== "undefined" && typeof history.replaceState === "function") {
    try { history.replaceState({ view: "setup" }, "", window.location.pathname + window.location.search); } catch (_) {}
  }
  if (typeof navigator !== "undefined" && "serviceWorker" in navigator && window.location && window.location.protocol === "https:") {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    });
  }
})();
