# Political Alignment Compass (GML-PAI v7.2.0) — Open Methodology & Reproducibility Specification

**Version:** GML-PAI v7.2.0  
**Live Application:** `https://politicalaxis.pages.dev/`  
**Production Data Bundle:** `gml_pai_v70_production_data.json`  
**Verification Script:** `reproduce_v70_benchmarks.py`  
**Architecture:** 100% client-side, serverless on-device psychometric engine (zero backend storage, zero user telemetry)

---

## 1. Construct Model: Six Axes & Sixteen Empirically Audited Archetypes

The **Global Multi-Dimensional Political Alignment Index (GML-PAI)** replaces legacy two-axis Western political grids with a six-dimensional latent ideological space ($\theta \in \mathbb{R}^6$, anchored on the global standardized $N(0,1)$ metric) designed to capture cross-cutting ideological coalitions across democracies and developing polities worldwide.

### 1.1 The Six Core Dimensions (C1–C6)

| Axis | Dimension Name | Low Pole ($-\theta$) | High Pole ($+\theta$) |
| :--- | :--- | :--- | :--- |
| **C1** | Economic Allocation & Delivery Mode | Market-led, targeted, lean state | Collective, universal, public provision |
| **C2** | Culture, Pluralism & Belonging | Traditional, cohesive, heritage-anchored | Cosmopolitan, pluralist, inclusive |
| **C3** | Governance & Civil Liberty | Centralized executive & order priority | Constitutional checks & civil rights |
| **C4** | Institutional Style & Populism | Technocratic, mediated, institutionalist | Anti-establishment, direct majoritarian |
| **C5** | Social Order & Status | Egalitarian, rehabilitative, low hierarchy | Hierarchical, punitive, authority-led |
| **C6** | Climate, Energy & Growth | Growth-first, fossil-pragmatic | Decarbonization-first, ecological limits |

### 1.2 Sixteen Empirically Audited Reference Archetypes

To translate a continuous 6D coordinate vector into an intuitive reference label without collapsing cross-cutting views, GML-PAI maps respondents to the nearest Euclidean centroid among **16 reference archetypes**—plus a **Balanced Centrist** classification triggered when $\text{RMS}(\theta) < 0.56$ and $\max_k |\theta_k| < 0.95$.

All 16 archetypes were empirically audited against **$N = 144{,}032$ high-reliability respondents ($\text{mrel} \ge 0.45$, $\ge 5$ valid dimensions, partial Euclidean distance scaled by $\sqrt{6/k}$) across 84 countries and 8 world regions** (equal-country-weighted on the global $z$-frame, combining WVS Wave 7, ESS Round 8, and ANES 2024). Zero archetypes fell below a $0.5\%$ global share (pure 16-cluster range: $1.85\%$ to $10.72\%$; mean nearest-centroid distance $1.664$; mean 2nd-minus-1st margin $0.293$).

| # | Archetype | Centroid Vector $[C1, C2, C3, C4, C5, C6]$ | Pure Global Share (%) | Production Share w/ Centrist (%) |
| :- | :--- | :--- | :---: | :---: |
| 1 | **Conservative Pragmatist** | `[-0.8, -0.4,  0.4, -0.8,  0.4, -0.4]` | 10.72% | 9.27% |
| 2 | **Civic Centrist** | `[ 0.2,  0.7,  0.8, -0.8, -0.3,  0.4]` | 9.83% | 7.13% |
| 3 | **Authoritarian State Socialist** | `[ 1.4, -0.9, -1.4, -0.5,  0.6, -0.9]` | 9.49% | 9.42% |
| 4 | **Communitarian Traditionalist** | `[ 0.7, -1.0, -0.4,  0.5,  0.5, -0.4]` | 9.49% | 7.80% |
| 5 | **Anti-Establishment Maverick** | `[ 0.0, -0.2, -0.5,  1.5,  0.3, -0.3]` | 8.58% | 7.69% |
| 6 | **Civic Nationalist** | `[-0.3, -0.8,  0.5,  0.3,  0.3, -0.6]` | 7.73% | 5.52% |
| 7 | **Eco-Populist** | `[ 1.0,  0.7,  0.3,  1.1, -0.6,  1.5]` | 6.80% | 6.09% |
| 8 | **Traditional Nationalist** | `[-0.9, -1.2, -0.9,  0.4,  0.9, -1.2]` | 6.33% | 6.25% |
| 9 | **Market Liberal** | `[-1.3,  0.6,  1.2, -0.7, -0.7, -0.5]` | 5.20% | 5.10% |
| 10 | **Right-Libertarian Populist** | `[-1.4,  0.3,  0.9,  1.2,  0.2, -1.2]` | 5.00% | 4.95% |
| 11 | **Green Pluralist** | `[ 1.0,  1.3,  1.2, -0.3, -0.7,  1.6]` | 4.60% | 4.60% |
| 12 | **Green Market Liberal** | `[-1.1,  0.9,  1.1, -0.6, -0.5,  1.3]` | 4.52% | 4.43% |
| 13 | **Technocratic Reformer** | `[-0.4,  0.4,  0.7, -1.3, -0.2,  0.3]` | 3.55% | 3.24% |
| 14 | **Social Democrat** | `[ 1.2,  0.9,  0.9, -0.6, -0.5,  0.9]` | 3.45% | 3.38% |
| 15 | **Left Populist** | `[ 1.4,  0.8,  0.4,  1.2, -0.6,  0.8]` | 2.85% | 2.83% |
| 16 | **Nationalist Populist** | `[-0.8, -1.2, -1.2,  1.3,  1.0, -1.4]` | 1.85% | 1.85% |
| — | *Balanced Centrist (center zone)* | *$\text{RMS}(\theta) < 0.56 \;\land\; \max_k |\theta_k| < 0.95$* | — | *10.46%* |

---

## 2. Exact Psychometric Engine

### 2.1 Multidimensional Graded Response Model (MGRM) with Acquiescence Control

Each calibrated item $j$ loads onto a primary dimension $d(j) \in \{1,\dots,6\}$ with discrimination $a_j > 0$ and four strictly ordered threshold parameters $b_{j,1} < b_{j,2} < b_{j,3} < b_{j,4}$ over $K=5$ ordered response categories $y \in \{0,1,2,3,4\}$. To separate substantive ideology from acquiescence (agree-bias), GML-PAI augments the 6D trait vector with a 7th nuisance parameter $\eta_{\text{acq}}$:

$$x = \begin{bmatrix} \theta_1, \dots, \theta_6, \eta_{\text{acq}} \end{bmatrix}^\top \in \mathbb{R}^7$$

For item $j$ with linear predictor $\zeta_j(x) = a_j \theta_{d(j)} + s_j \eta_{\text{acq}}$ (where $s_j \in \{-1, 0, +1\}$ captures agree-keyed vs. reverse-keyed Likert polarity, and $s_j = 0$ for balanced forced-choice trade-offs), the cumulative boundary probabilities follow the logistic Graded Response Model:

$$P^*_{j,k}(x) = \sigma\!\left(\zeta_j(x) - a_j b_{j,k}\right), \quad k \in \{1,2,3,4\}, \quad P^*_{j,0} = 1, \quad P^*_{j,5} = 0$$

$$P(Y_j = k \mid x) = P^*_{j,k}(x) - P^*_{j,k+1}(x), \quad k \in \{0,1,2,3,4\}$$

where $\sigma(u) = (1 + e^{-u})^{-1}$.

### 2.2 7D Laplace-Approximated MAP Estimation

Given a region-specific symmetric positive-definite (SPD) $6 \times 6$ prior covariance matrix $\Sigma_R$ and an independent acquiescence prior $\eta_{\text{acq}} \sim \mathcal{N}(0, \sigma_\eta^2)$ with $\sigma_\eta = 0.65$ ($\sigma_\eta^2 = 0.4225$), the block-diagonal $7 \times 7$ prior precision matrix is:

$$P_0 = \begin{bmatrix} \Sigma_R^{-1} & \mathbf{0} \\ \mathbf{0}^\top & \sigma_\eta^{-2} \end{bmatrix}$$

The negative log-posterior objective minimized via damped Newton-Raphson (up to 35 iterations with backtracking line search, bounded to $[-3.5, +3.5]^7$) is:

$$\mathcal{L}(x) = \frac{1}{2} x^\top P_0 x - \sum_{j \in \mathcal{O}} \log P(Y_j = y_j \mid x)$$

At the mode $\hat{x}_{\text{MAP}}$, the observed Hessian $H(\hat{x}) = P_0 + \sum_{j \in \mathcal{O}} w_j g_j g_j^\top$ (with $w_j = \max(-\partial^2 \log P_j / \partial \zeta_j^2, 10^{-6})$) yields the Laplace posterior covariance $\Sigma_{\text{post}} = H(\hat{x})^{-1}$ and axis-specific standard errors $\text{SE}_k = \sqrt{(\Sigma_{\text{post}})_{kk}}$.

### 2.3 D-Optimal CAT, Precision-Adaptive Stopping, and True Skip Handling

- **D-Optimal Item Selection:** After balanced seed items establish initial polarity coverage across C1–C6, each subsequent item $j$ is chosen from the active pool to maximize expected D-optimality—equivalently minimizing $\det(\Sigma_{\text{post}, 6 \times 6})$ via the matrix determinant lemma using expected Fisher information at $\hat{x}$.
- **Precision-Adaptive Stopping Rule:** In addition to fixed-length modes—Quick (24 items), Standard (36 items), and Comprehensive (48 items)—GML-PAI v7.0 supports **Precision-Adaptive CAT**, which terminates dynamically once every core axis satisfies $\max_{k \in \{1..6\}} \text{SE}_k \le 0.42$ (subject to minimum coverage and maximum item caps).
- **True Skip / No Opinion Handling:** Skipping an item records a genuine zero-information observation (omitted from $\mathcal{O}$ rather than imputed as a neutral midpoint `2`), preserving unbiased posterior location and honestly widening $\text{SE}_k$ on skipped axes while allowing the CAT selector to draw alternative items from the reserve bank.

### 2.4 Monte Carlo Adaptive Benchmarks

Across $N = 240$ simulated respondents per mode (from `cat_benchmark` in `gml_pai_v70_production_data.json`):

| Mode | Items | Mean 6D RMSE | Mean 6D Corr. $r$ | Mean Post. SE | $\eta_{\text{acq}}$ Recovery $r$ | Party Top-1 Acc. | True Top-1 in Top-3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Quick** | 24 | 0.5428 | 0.8397 | 0.5201 | 0.7912 | 58.3% | 86.3% |
| **Standard** | 36 | 0.4632 | 0.8857 | 0.4492 | 0.8607 | 64.6% | 89.2% |
| **Comprehensive** | 48 | 0.4146 | 0.9091 | 0.4043 | 0.8986 | 67.1% | 92.5% |

### 2.5 Person-Fit & Response Hygiene (Snijders $l_z^*$)

Response quality is audited using the asymptotically standardized **Snijders $l_z^*$** person-fit statistic extended to the 7D model (including $\eta_{\text{acq}}$ and finite-sample MAP effective degrees-of-freedom centering), flagged below $-1.05$, paired with longstring detection, alternating-response ratios, odd-even split consistency ($\ge 30$ responses), and a neutral-midpoint exemption that restricts false-positive flags on genuine centrists to $0.17\%$.

---

## 3. Party Matching, Hybrid Archetype Posteriors & Serverless Friend Comparison

### 3.1 Uncertainty-Weighted & Salience-Weighted Distance ($d_W$)

For a respondent with posterior $(\hat{\theta}, \Sigma_{\text{post}})$ and a candidate party $p$ with position vector $p_v$ and axis standard errors $\text{SE}_p$:

1. **Active Dimension Mask:** $\mathcal{A} = \{1,\dots,6\}$ if party $p$ has direct or GPS-bridged C6 (`c6p = false`), and $\mathcal{A} = \{1,\dots,5\}$ if C6 is unmeasured (`c6p = true`).
2. **Optional Issue Salience Weighting:** Users may optionally prioritize up to 3 core axes ($\mathcal{S}$). Unnormalized weights are $\tilde{w}_k = 1.5$ for $k \in \mathcal{S}$ and $1.0$ otherwise, renormalized over $\mathcal{A}$ so $\sum_{k \in \mathcal{A}} w_k = 1$.
3. **Weighted Squared Distance & Similarity:**
   $$d_W^2(\hat{\theta}, p) = \sum_{k \in \mathcal{A}} w_k (\hat{\theta}_k - p_{v,k})^2, \qquad \text{Match}\% = 100 \cdot \exp\!\left(-\frac{d_W^2}{2\tau^2}\right), \quad \tau = 1.25$$
4. **Full-Covariance 90% Confidence Intervals:** Letting $\Sigma_{\text{tot}} = \Sigma_{\text{post},\mathcal{A}} + \text{diag}(\text{SE}_{p,\mathcal{A}}^2)$ and $W = \text{diag}(w_{\mathcal{A}})$, the exact quadratic-form delta-method variance is:
   $$\text{Var}(d_W^2) = 4(\Delta^\top W)\Sigma_{\text{tot}}(W\Delta) + 2\,\text{tr}\!\left((W\Sigma_{\text{tot}})^2\right), \qquad \Delta = \hat{\theta}_{\mathcal{A}} - p_{v,\mathcal{A}}$$
   yielding 90% similarity bounds $100 \cdot \exp\!\left(-\max(0,\, d_W^2 \pm 1.64485\,\sqrt{\text{Var}(d_W^2)}) / (2\tau^2)\right)$. This formulation avoids granting an artificial distance bonus to parties with high expert uncertainty while faithfully propagating both respondent and party uncertainty into the confidence interval. Because the plug-in distance intentionally retains finite respondent and expert-survey standard errors without subtracting an expected noise floor, an ideological twin with identical latent coordinates naturally caps near ~89.7% rather than piling up at 100%, visually reflecting irreducible measurement uncertainty.

### 3.2 Hybrid Archetype Posterior Probability Sampling

Because respondents near the boundary between two archetypes can legitimately straddle neighboring clusters, GML-PAI v7.0 draws Monte Carlo samples $\theta^{(m)} \sim \mathcal{N}(\hat{\theta}, \Sigma_{\text{post}, 6\times 6})$ via Cholesky factorization of the $6 \times 6$ posterior covariance matrix and computes each archetype's posterior assignment probability—surfacing hybrid profiles (e.g., *58% Civic Centrist / 31% Social Democrat*) whenever posterior probability is split across adjacent clusters.

### 3.3 Serverless High-Precision `#r=` Share Link & Friend Comparison Math

Optional result sharing packs the respondent's hygiene status, country code, item count, salience bitmask, $\hat{\eta}_{\text{acq}}$, 6 axis estimates $\hat{\theta}_1..\hat{\theta}_6$ (`int16` at $0.000125\,\text{SD}$ resolution), 6 standard errors (`uint16` at $0.0001$), all 15 off-diagonal posterior correlations (`int16` at $0.0001$), and optional custom salience weights into a **60/63-byte `0xC0` v2 binary payload** encoded as 80/84 Base64URL characters (`https://politicalaxis.pages.dev/#r=<80–84 chars>`, while retaining full backward compatibility with legacy 39/42-byte `0x80` and JSON `#r=` links). Decoding enforces a symmetric positive-semidefinite (Cholesky SPD) check on the reconstructed $6 \times 6$ covariance matrix, eliminating quantization drift and preserving 90% party-match CI parity with zero server storage.

When comparing two profiles $(\hat{\theta}^{(A)}, \Sigma^{(A)})$ and $(\hat{\theta}^{(B)}, \Sigma^{(B)})$ in **Friend Comparison** mode, axis-by-axis alignment and overall agreement are computed client-side directly from the decoded 6D vectors and combined uncertainty $\Sigma^{(A)} + \Sigma^{(B)}$.

---

## 4. Empirical Data Grounding

### 4.1 Nine Regional SPD Covariance Matrices & Empirical Percentile CDFs

GML-PAI anchors both its Bayesian priors and its empirical population percentiles in **$N = 285{,}816$ respondents across 122 countries** harmonized from WVS Wave 7, ESS Rounds 10 (ed. 3.2) & 11 (ed. 2.0), Afrobarometer Rounds 8–9, Latinobarómetro 2020/2023, LAPOP 2023, and Asian Barometer Wave 5.

- **9 SPD Covariance Priors:** 1 Global pooled matrix ($\lambda_{\min} = 0.5023$) + 8 regional matrices (all strictly symmetric positive-definite, $\lambda_{\min} \in [0.3200, 0.5353]$):
  - Western Europe ($n = 88{,}121$, $\lambda_{\min} = 0.4734$)
  - Eastern Europe ($n = 64{,}414$, $\lambda_{\min} = 0.5202$)
  - Sub-Saharan Africa ($n = 53{,}509$, $\lambda_{\min} = 0.5074$)
  - East & South Asia ($n = 29{,}144$, $\lambda_{\min} = 0.5353$)
  - MENA ($n = 18{,}184$, $\lambda_{\min} = 0.4194$)
  - Latin America ($n = 15{,}698$, $\lambda_{\min} = 0.5168$)
  - North America ($n = 13{,}876$, $\lambda_{\min} = 0.3200$)
  - Oceania ($n = 2{,}870$, $\lambda_{\min} = 0.5040$)
- **9 Empirical Percentile CDF Tables:** Equal-country-weighted 21-knot quantile tables ($p \in \{0, 5, 10, \dots, 100\}$) stored as integer $\theta \times 100$ on the Global $N(0,1)$ frame. Three low-reliability regional C6 cells (`Oceania:C6`, `Latin America:C6`, `East & South Asia:C6`, where $\text{mrel} < 0.45$) transparently fall back to the parametric $N(0,1)$ CDF.

### 4.2 805 Political Parties & the GPS 2019 C6 Bridge (Upgrade #7)

The production library covers **805 verified political parties across 144 countries** (406 CHES parties: 279 `CHES_2024_EU`, 110 `CHES_2020_LA`, 11 `CHES_2022_IL`, 6 `CHES_2023_CA`; plus 399 `V-Party_v2` parties).

Prior to v7.0, all 399 V-Party v2 parties lacked an empirical C6 (Climate, Energy & Growth) score, restricting full 6-axis party matching to 406 parties in 45 countries ($50.43\%$). In v7.0, GML-PAI bridges V-Party v2 parties to the **Global Party Survey (GPS) 2019** variable `V12` (*Environment vs. Economic Growth*, 0–10 expert scale, minimum 3 experts) via **PartyFacts** IDs (231 matches) and verified ISO2 name/abbreviation crosswalks (8 matches):

- **Bridge Coverage Closure:** **239 newly bridged V-Party parties** ($59.9\%$ of the V-Party gap; 10 additional matches skipped for $< 3$ experts), expanding full 6-axis coverage from 406 to **645 parties ($80.12\%$) across 117 countries** (+72 net new 6-axis countries: Sub-Saharan Africa +65, East & South Asia +61, Eastern Europe +42, Latin America +31, MENA +23, Oceania +15, North America +2).
- **Calibration & Cross-Validation ($N = 239$ overlap across 45 countries):**
  $$\widehat{C6} = 1.475742 - 0.322301 \cdot \text{GPS}_{V12}$$
  - In-sample Pearson $r = 0.8668$ ($r_{\text{raw}} = -0.8668$), $R^2 = 0.7513$, RMSE $= 0.4473$.
  - 5-fold cross-validation (seed 42): $r_{\text{CV}} = 0.8639$, $R^2_{\text{CV}} = 0.7464$, **$\text{RMSE}_{\text{CV}} = 0.4517$**, $\text{MAE}_{\text{CV}} = 0.3494$.
- **Propagated Standard Error Formula:** Every bridged party carries an honestly inflated C6 standard error combining GPS expert uncertainty with out-of-sample bridge error:
  $$\text{SE}_{C6,\text{bridged}} = \sqrt{\left(|\hat{\beta}_1| \cdot \text{SE}_{\text{GPS},V12}\right)^2 + \text{RMSE}_{\text{CV}}^2}$$
  (bridged $\text{SE}_{C6}$ range: $0.4552$ to $1.6736$, median $0.5950$).
- **Honest Masking:** The remaining **160 unmatched V-Party parties** retain `c6p = true` (`c6src = "none"`) and are strictly excluded from C6 distance calculations and C6 radar overlays—never silently imputed.

---

## 5. Item Bank Readability & Construct Hygiene

The 112-item production bank comprises **48 Tier-1 Core items**, **48 Tier-1 Pilot Reserve items** (16 items per axis C1–C6, each strictly 50/50 polarity-balanced: 8 positive, 8 negative), and **16 Tier-3 Module items** (M1, M5, M6, M7; 4 items each, 50/50 polarity-balanced; 104 IRT-calibrated items with $a_j \in [1.25, 1.50]$, $\bar{a} = 1.3853$, $b_{j,k} \in [-2.85, 2.85]$, zero non-monotonic thresholds, plus 8 non-IRT Tier-3 descriptive items: `M1-01/02/07/08` and `M5-01..04`).

In v7.0, a full-bank readability and construct hygiene audit using `pyphen` (Hunspell `en_US`) identified 15 items for surgical plain-language refinement (targeting elevated Flesch-Kincaid grade levels, policy jargon such as *"cabinet"*, *"auditors"*, *"mineral veins"*, *"after-tax business margins"*, and a dual-actor stem in `C3-07`). Applying all 15 polarity-preserving rewrites improved bank-wide readability:

| Metric (112 Items) | Pre-Rewrite (v6.8.2) | Post-Rewrite (v7.0) | Delta |
| :--- | :---: | :---: | :---: |
| Mean Flesch-Kincaid Grade | 5.90 | **5.59** | $-0.31$ |
| Median Flesch-Kincaid Grade | 5.99 | **5.82** | $-0.17$ |
| Max Overall FK Grade | 8.41 | **7.57** | $-0.84$ |
| Items with FK Grade $> 8.0$ | 4 | **0** | $-4$ |
| Mean Flesch Reading Ease | 76.78 | **78.62** | $+1.84$ |
| Mean Word Count (prompt + poles) | 23.47 | **23.16** | $-0.31$ |
| US-Specific Idioms / Unresolved Double-Barreled Flags | 0 / 3 | **0 / 0** | Clean |

Every item also ships with a plain-English ELI5 explainer (`eli5` map, 112/112 coverage) to reduce construct misunderstanding among non-specialist respondents.

---

## 6. Explicit Scientific Limitations

GML-PAI v7.0 is engineered for methodological transparency. Users and researchers should account for four explicit limitations:

1. **Pending Large-Sample Live Human IRT Calibration:** Item discrimination ($a_j$) and threshold ($b_{j,k}$) parameters are currently theory- and simulation-calibrated rather than estimated from a large multi-country live human pilot. Until post-pilot empirical recalibration (MGRM + DIF invariance testing) is completed, 90% confidence intervals should be interpreted as model-conditional precision bounds.
2. **English-Only Instrument:** All 112 items and ELI5 explainers are currently authored in plain global English (mean FK Grade 5.59). Cross-linguistic measurement invariance requires formal TRAPD translation, cognitive interviewing, and multi-group CFA/IRT equivalence checks before launching localized editions.
3. **Static Party Snapshots:** Party positions reflect the most recent expert waves (CHES 2024 Europe, CHES 2023 Canada, CHES 2022 Israel, CHES 2020 Latin America, V-Party v2, and GPS 2019 for bridged C6). Rapid party realignments, mergers, or post-2024 platform shifts are not reflected until future survey waves are harmonized.
4. **Zero-Telemetry Privacy Trade-Off:** Because the application stores zero user responses on any server, it cannot automatically harvest organic user traffic for passive item recalibration or live norm updates. Empirical recalibration will require an explicit, opt-in research study with informed consent.

---

## 7. Licensing & Primary Academic Citations

### 7.1 Licensing

- **Party Dataset (`parties`):** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) — adapted from CHES 2024/2023/2022/2020, V-Party v2, and Global Party Survey 2019 (CC0 1.0) via PartyFacts (CC BY-SA 4.0).
- **Regional Covariance Priors & Percentiles (`priors`, `percentiles`):** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) — incorporating ESS Rounds 10/11 and global comparative surveys.
- **Assessment Items, ELI5 Explainers & Client Code:** All rights reserved © 2026 Political Alignment Compass.

### 7.2 Primary Academic Citations

1. **CHES 2024:** Rovny, J., Bakker, R., Hooghe, L., Jolly, S., Marks, G., Polk, J., Steenbergen, M., & Vachudova, M. A. (2025). 2024 Chapel Hill Expert Survey (CHES). *Electoral Studies*. DOI: `10.1016/j.electstud.2025.102981`.
2. **CHES Trend:** Jolly, S., Bakker, R., Hooghe, L., Marks, G., Polk, J., Rovny, J., Steenbergen, M., & Vachudova, M. A. (2022). Chapel Hill Expert Survey trend file, 1999–2019. *Electoral Studies*, 75, 102420.
3. **V-Party v2:** Lindberg, S. I., Düpont, N., Higashijima, M., Kavasoglu, Y. B., Marquardt, K. L., Bernhard, M., et al. (2022). *Varieties of Party Identity and Organization (V-Party) Dataset V2*. Varieties of Democracy (V-Dem) Project.
4. **Global Party Survey 2019:** Norris, P. (2020). *Global Party Survey, 2019* (V3.0). Harvard Dataverse. DOI: `10.7910/DVN/WMGTNS (CC0 1.0 Public Domain)` (CC0 1.0 Universal).
5. **PartyFacts Crosswalk:** Döring, H., & Regel, S. (2019). Party Facts: A database of political parties worldwide. *Party Politics*, 25(2), 97–109.
6. **World Values Survey Wave 7:** Haerpfer, C., Inglehart, R., Moreno, A., Welzel, C., Kizilova, K., Diez-Medrano, J., Lagos, M., Norris, P., Ponarin, E., & Puranen, B. (2022). *World Values Survey: Round Seven – Country-Pooled Datafile Version 5.0*. JD Systems Institute & WVSA Secretariat.
7. **European Social Survey (ESS R10/R11):** ESS ERIC (2023/2024). *ESS Round 10 (ed. 3.2) & Round 11 (ed. 2.0)*. Sikt – Norwegian Agency for Shared Services in Education and Research (`https://ess.sikt.no/`). ESS ERIC bears no responsibility for analysis or interpretation.
8. **Afrobarometer:** Afrobarometer Data, Rounds 8 & 9 (2019–2023), available at `https://www.afrobarometer.org/`.
9. **Latinobarómetro:** Corporación Latinobarómetro (2020/2023). *Latinobarómetro Surveys 2020 & 2023*, Santiago, Chile (`https://www.latinobarometro.org/`).
10. **LAPOP AmericasBarometer:** LAPOP Lab (2023). *The AmericasBarometer 2023*, Vanderbilt University (`https://www.vanderbilt.edu/lapop/`).
11. **Asian Barometer:** Asian Barometer Survey Wave 5 (2018–2022), Center for East Asia Democratic Studies, National Taiwan University (`https://www.asianbarometer.org/`).

## 8. v7.0.4 Hardening, Uncertainty Propagation & Full Citations

- **V-Party C5 Bridge Uncertainty Propagation:** All 399 V-Party v2 rows (`c5p: true`) carry propagated empirical OLS-bridge uncertainty in `se[4]`, computed as $\text{SE}_{C5,\text{bridged}} = \sqrt{\text{SE}_{\text{base}}^2 + 0.4300^2}$, where $0.4300$ is the empirical residual RMSE of the V-Party C5 bridge evaluated against the 406 ground-truth CHES parties ($r = 0.8362$).
- **Regional & European CHES SE Fallbacks:** The 134 CHES rows (127 regional CHES rows across Latin America 2020, Israel 2022, and Canada 2023 plus 7 CHES Europe 2024 rows) where item-level expert SDs are not published use median CHES Europe 2024 axis-level fallback SEs.
- **Core + Pilot Reserve Pooling & Axis C5 Cross-Loading:** After the 6 polarity-balanced seed items, the 6D A-optimal CAT engine pools all 96 Tier 1 items (48 Core + 48 Pilot Reserve) with provisional pre-pilot IRT parameters. Axis C5 integrates hierarchy, meritocracy, and traditional-duty facets and exhibits moderate empirical cross-loading with C2 (global $r = -0.41$).
- **10-Check Client-Side Anti-Gaming & Response Hygiene:** In addition to Snijders $l_z^*$, extreme straightlining ($\ge 12$ consecutive `1`/`2`/`4`/`5`), alternating bots, odd-even split-half consistency, and antonym contradiction, v7.0.4 enforces: (i) active skip-rate missingness (`HIGH_OFFSCALE_MISSINGNESS` $>30\%$), (ii) midpoint straightlining (`MIDPOINT_STRAIGHTLINING`: $\ge 12$ consecutive `3`s or $\ge 85\%$ `3`s over $\ge 18$ items), (iii) cyclic pattern detection (`CYCLIC_PATTERN_GAMING`: $\ge 80\%$ monotonic period-5 `1-2-3-4-5` / `5-4-3-2-1` transitions over $\ge 15$ items), and (iv) non-midpoint single-value dominance (`>=85%` over `>=18` items) and low-amplitude ABAB alternation (`oscRatio >= 0.88` over `>=16` items), (v) extreme acquiescence (`EXTREME_ACQUIESCENCE`: $|\eta_{\text{acq}}| \ge 2.0$ over $\ge 12$ items), and (vi) strictly in-memory rapid-speeding detection (`RAPID_SPEEDING_PATTERN`: median per-item latency $<700\text{ ms}$ over $\ge 12$ items via `performance.now()`, zero storage or telemetry).
- **Percentile Tie-Run Midpoint & Covariance Symmetry:** `computeEmpiricalPercentile()` returns the midpoint of flat-plateau quantile tie runs $[k_{\text{lo}}, k_{\text{hi}}]$, eliminating cliff jumps; `isSymmetricPsd6(M)` explicitly verifies $|M_{ij} - M_{ji}| \le 10^{-6}$ before Cholesky decomposition.
- **Complete License Attributions:** `parties` (CC BY-SA 4.0); `priors`, `percentiles`, and `archetype_shares` (CC BY-NC-SA 4.0); `supplemental_parties`, `items`, and `code` (All rights reserved, © 2026 Political Alignment Compass).
- **Additional Formal Citations:**
  - Martínez-Gallardo, C., et al. (2022). *Chapel Hill Expert Survey — Latin America 2020*. Party Politics, `doi:10.1177/13540688221085429`.
  - Rahat, G., et al. (2023). *Chapel Hill Expert Survey — Israel 2022* (`https://www.chesdata.eu/ches-israel`).
  - Bakker, R., et al. (2024). *Chapel Hill Expert Survey — Canada 2023* (`https://www.chesdata.eu/ches-canada`).
  - Döring, H., & Regel, S. (2019). *Party Facts: A database of political parties worldwide*. Party Politics, `doi:10.1177/1354068818820671`.
  - Döring, H., & Manow, P. (2024). *Parliaments and governments database (ParlGov)* (`https://www.parlgov.org/`).
  - European Social Survey Round 10 (`doi:10.21338/NSD-ESS10-2020`) & Round 11 (`doi:10.21338/ess11e02_0`), Afrobarometer Data Rounds 8 & 9 (`https://www.afrobarometer.org/`), Latinobarómetro 2020/2023 (`https://www.latinobarometro.org/`), AmericasBarometer by LAPOP 2023 (`https://www.vanderbilt.edu/lapop/`), and Asian Barometer Survey Wave 5 (`https://www.asianbarometer.org/`).

## 9. v7.1.0 Hardening, Strict CSP Split, Psychometric Calibrations & Readability Pass

- **Zero-`'unsafe-inline'` Strict CSP Architecture:** Extracted `/styles.css` and `/app.js` as standalone static assets (keeping `#gml-pai-data` embedded in `index.html` with zero runtime `fetch()` calls), removed all 9 inline `style="..."` attributes in favor of CSS classes and CSSOM `applyDynamicBarStyles()`, and enforced `script-src 'self' https://static.cloudflareinsights.com; style-src 'self'; object-src 'none'; upgrade-insecure-requests` in `_headers`.
- **Plain-English ELI5 Rewrite (112/112 Items):** Rewrote all 112 `eli5` and `sides` boxes into neutral plain English (mean Flesch-Kincaid Grade Level reduced from **13.19** to **5.44**, max **8.39**, matching the Grade 5.60 item bank) and corrected `C1-R08` to explain private vs. state-owned commercial banking. Zero item prompts, polarities, or IRT parameters were modified.
- **Exact 7D MAP Snijders $l_z^*$ Calibration:** Replaced the diagonal `dimCov[d] / dimInfo[d]` approximation with the exact $7 \times 7$ posterior-covariance projection $c = \Sigma_{\text{post}} \cdot \text{cov}_{\text{dim}}$ and updated the person-fit flag threshold calibrated to `-1.40` (empirically ~2.3 SD below the 7D MAP honest mean +0.60, keeping honest false positives under 1.5% while maintaining strong random-uniform bot detection).
- **Salience-Weighted Balanced Centrist & Unified MC Posterior:** Made the Balanced Centrist gate salience-weighted (`wRms < 0.45 && wMaxAbs < 0.78`), included Balanced Centrist inside the 200-draw Cholesky Monte Carlo uncertainty posterior rather than short-circuiting to `primaryProb = 1.0`, unified the salience-weighted Euclidean distance metric across MC draws and tie-breakers, and documented the distinction between the 16-way forced partition (99.99% due to rounding) and the separate Balanced Centrist center exclusion zone (10.46%).
- **Empirically Calibrated Adaptive Precision (`±0.48` SE):** Updated the Precision-Adaptive CAT stopping rule from `±0.42` to `±0.48` (empirically verified 28–48 items, median 34, 1.3% cap rate across 80 multi-region simulations).
- **Offline PWA, Accessibility & Global Search:** Added `/sw.js` (network-first static app-shell cache, zero user-data storage) and separate `icon-maskable-512.png` (`"purpose": "maskable"`), upgraded `#global-country-search` to match party abbreviations/full names and endonyms/non-Latin country names, fixed `#btn-salience-reset` clearing stale `salMask`, added WCAG 2.2 AA focus-visible contrast on `.bg-ink` containers, darkened hover borders (`>= 3.0:1`), formatted Radar SVG `<desc>` with percentage + signed $\theta$, and added full clickable DOIs/URLs for all survey and party data sources.

- **v7.1.1 Hotfixes & Polish:** Fixed an in-place `.sort()` indexing bug in `classifyArchetype()` (`rankedArch.find(c => c.isBalanced)`), removed the duplicate `overflow-x: hidden` rule overriding `overflow-x: clip` in `styles.css`, added dark-mode `#1E1D1B` surface and button contrast overrides for `#res-shared-banner.bg-ink`, removed the 308-redirecting `/index.html` entry from `sw.js` `APP_SHELL`, added relevance-tier ranking (exact ISO-2 / party acronym / prefix first) plus native party aliases and an `aria-live="polite"` match counter to `#global-country-search`, and tuned the 7D MAP Snijders $l_z^*$ cutoff to `-1.40`.

## 10. v7.2.0 Precision, Accessibility, CSS Architecture & Data-Hygiene Upgrades

- **Higher-Precision `#r=` Share-Hash Quantization (`0xC0` v2 format):** Upgraded shareable URL encoding from 8-bit `se6`/`rij` and `0.001`-step `theta6` (`0x80`, 39/42 B) to `int16`/`uint16` (`0xC0`, 60/63 B; `0.000125` SD resolution on `theta6`, `0.0001` on `se6` and `covPost6` correlations), eliminating Monte Carlo archetype boundary flips on share-link reload while retaining full backward compatibility with legacy `0x80` and JSON `#r=` links.
- **Accidental Mid-Quiz Refresh Guard (`beforeunload`):** Prompts before navigating away or pull-to-refreshing **only** while mid-quiz (`>= 1` answered item), preserving 100% zero-storage and zero-cookie privacy.
- **WCAG 2.1.4 Single-Key Shortcut Toggle:** Added a `Keys (1–5)` toggle in the quiz footer (`#chk-shortcuts`) so voice-control users can disable single-character shortcuts (`1–5`, `0–9`, `t`, `+`) without affecting `Tab`, `Enter`, or Arrow navigation.
- **CSS Custom Properties Dark-Mode Architecture:** Replaced 74 duplicated explicit/system dark-mode rules in `styles.css` with semantic CSS custom properties scoped strictly inside `@media screen` (preventing light/dark drift and print leakage) and pruned 4 unused utility classes.
- **5-Axis Party Data Hygiene (`c6p: true`):** Nulled out placeholder `v[5]` coordinates (`null`) on all 160 legacy 5-axis V-Party v2 rows in `gml_pai_v70_production_data.json`, with explicit `Number.isFinite` radar guards in `app.js` and strict schema assertions in `reproduce_v70_benchmarks.py`.
- **Service Worker Cache Bump:** Updated `sw.js` (`CACHE_NAME = "gml-pai-v7.2.0"`).
