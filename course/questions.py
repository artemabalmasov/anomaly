"""Question bank: exactly five questions per module (checked by tests/test_course.py).

Numeric answers are computed with the course library, so the key cannot drift
from the code the notebooks use.
"""
from .iforest import c, score_from_path
from .metrics import precision_from_rates

MODULES = {
    "M01": "Framing anomalies and evaluating under an alert budget",
    "M02": "Isolation Forest from first principles",
    "M03": "Variants: Extended IF, SCiForest, Fair-Cut Forest, density scoring",
    "M04": "Beyond trees: Deep Isolation Forest, ECOD and foundation models",
    "M05": "Features beat algorithms: causal behavioural features",
    "M06": "Explaining alerts and taming false positives",
    "M07": "Ensembles, rank fusion and case-level alerting",
    "M08": "Aggregates I: from rows to entities and windows",
    "M09": "Aggregates II: time series of aggregates",
    "M10": "Aggregates III: distributions, rates and digits",
    "M11": "Aggregates IV: multidimensional cubes and root-cause drill-down",
    "M12": "Aggregates V: streams, change points and drift",
}


def q(module, prompt, answer, explain, choices=None, kind=None, tol=0.01):
    kind = kind or ("numeric" if choices is None else ("multi" if isinstance(answer, list) else "mc"))
    return dict(module=module, prompt=prompt, answer=answer, explain=explain,
                choices=choices or [], kind=kind, tol=tol)


QUESTIONS = [
    # ------------------------------------------------------------------ M01
    q("M01", "Eight payments of $9,500 to eight new beneficiaries within 48 hours, each unremarkable "
             "on its own, are an example of which anomaly type?",
      "c", "Collective anomalies are sets of observations that are anomalous together. Structuring "
           "is the classic payments example; no single row stands out.",
      ["point anomaly", "contextual anomaly", "collective anomaly", "label noise"]),
    q("M01", "A detector has TPR 0.90 and FPR 0.01. Fraud prevalence is 0.2%. What is its precision? "
             "(two decimals)",
      round(precision_from_rates(0.90, 0.01, 0.002), 4),
      "precision = TPR*pi / (TPR*pi + FPR*(1-pi)) = 0.0018 / (0.0018 + 0.00998) = 0.15. At low base "
      "rates even a 1% FPR swamps the true alerts: the base-rate fallacy.", tol=0.01),
    q("M01", "With 1.9% anomalies, why does the whitepaper lead with Average Precision rather than ROC-AUC?",
      "b", "ROC-AUC weighs the whole ranking, including the millions of easy negatives; it can be "
           "0.97 while the top of the list is mostly false alarms. AP and recall at the budget measure "
           "the part of the ranking analysts actually see.",
      ["ROC-AUC cannot be computed for imbalanced data",
       "ROC-AUC is dominated by easy negatives and barely reacts to the top of the ranking analysts review",
       "AP is threshold-free and ROC-AUC is not",
       "AP is always higher than ROC-AUC"]),
    q("M01", "An analyst team can review 2% of daily volume. Which metrics fit that operating constraint? "
             "(select all)",
      ["a", "b", "d"], "Recall and precision at the budget, and event-level recall at the budget, all use "
                       "the top-2% cut. Accuracy is useless at 98% normal data: flag nothing, score 98%.",
      ["recall at the 2% budget", "precision at the 2% budget", "accuracy",
       "event-level recall at the 2% budget"]),
    q("M01", "The study fits detectors transductively: on the very eval-window rows they score. What does "
             "the burn-in experiment show about that choice?",
      "a", "Fitting only on the anomaly-free 30-day burn-in gave AP 0.674 against 0.698 transductive. "
           "With ~2% contamination and sub-sampling, iForest barely cares, so either protocol is acceptable.",
      ["Clean (burn-in) fitting gives similar AP (0.674 vs 0.698): contamination at 2% hardly hurts iForest",
       "Clean fitting doubles AP", "Transductive fitting leaks labels",
       "Burn-in fitting makes iForest supervised"]),
    # ------------------------------------------------------------------ M02
    q("M02", "What is c(256), the average path length used to normalise iForest scores with psi=256? "
             "(two decimals)", round(c(256), 4),
      "c(n) = 2H(n-1) - 2(n-1)/n with H(i) ~ ln(i) + 0.5772. For n=256: 2(ln 255 + 0.5772) - 2*255/256 "
      "= 10.24.", tol=0.01),
    q("M02", "A point's mean path length equals c(psi). What is its anomaly score s?", 0.5,
      "s = 2^(-E[h]/c(psi)) = 2^-1 = 0.5. Scores well above 0.5 mean isolated faster than average.", tol=0.001),
    q("M02", "Why is each tree grown on a small sub-sample (psi=256) rather than all the data?",
      "c", "Sub-sampling thins the normal mass so clustered anomalies stop masking each other and "
           "normals near anomalies stop getting swamped. It also makes training O(t*psi*log psi), "
           "independent of n.",
      ["To make trees deeper", "Because isolation needs labels",
       "It reduces swamping and masking, and makes cost independent of n",
       "It guarantees each tree sees every anomaly"]),
    q("M02", "With psi=256, what is the height limit of each tree?", 8.0,
      "ceil(log2 256) = 8, roughly the average depth of a random BST of 256 points. Deeper nodes only "
      "separate normal points from each other, which is wasted work; c(size) fills in the rest.", tol=0.001),
    q("M02", f"A point has mean path length 2.0 with psi=256. Its score is about "
             f"{score_from_path(2.0, 256):.2f}. Which statement is right?",
      "b", "s = 2^(-2/10.24) = 0.87. It is isolated after about two random cuts, far faster than the "
           "10.2 expected for a typical point, so it is a strong anomaly candidate.",
      ["It is typical: scores near 1 are normal", "It is a strong anomaly candidate",
       "The score is undefined because 2 < log2(256)", "It must be a duplicate point"]),
    # ------------------------------------------------------------------ M03
    q("M03", "On a single round Gaussian blob, the iForest score map shows a bright 'cross' along the "
             "axes through the centre. What causes it?",
      "a", "Axis-parallel cuts make regions aligned with the data's coordinate ranges look denser than "
           "they are. Extended IF's random hyperplanes remove the artefact.",
      ["Axis-parallel splits, which create rectangular score artefacts",
       "Too many trees", "A bug in c(n)", "The sub-sample is too large"]),
    q("M03", "In Extended IF on d features, what does extension_level = 0 reproduce?",
      "c", "Level 0 keeps one non-zero coefficient in the random normal vector: that is an axis-parallel "
           "split, i.e. classic iForest. Level d-1 uses fully random hyperplanes.",
      ["A fully extended forest", "A deep isolation forest", "The classic axis-parallel iForest",
       "A random cut forest"]),
    q("M03", "In the whitepaper, SCiForest scored AP 0.371, well below iForest at 0.698, yet it found 100% "
             "of high-risk-corridor events. Why?",
      "b", "Gain-guided hyperplanes lock onto the most separable direction (receiver_risk). That direction "
           "finds every high-risk corridor but starves the other families: guided splitting trades "
           "breadth for depth.",
      ["it needs labels", "its gain-guided splits lock onto the single most separable feature and neglect the rest",
       "it was trained on too few trees", "it cannot handle 15 features"]),
    q("M03", "Density scoring (Cortes 2021) scores a point by",
      "d", "Instead of depth, density scoring uses the number of training points in x's terminal node "
           "relative to the node's volume. In the paper's study it was the best single isotree variant (AP 0.743).",
      ["the depth of its leaf only", "the distance to its nearest neighbour",
       "a neural reconstruction error", "how few sample points share its terminal node relative to the node's size"]),
    q("M03", "Fair-Cut Forest picks split thresholds",
      "a", "Fair-cut chooses the threshold that best balances the two sides' pooled standard deviation, "
           "giving more informative splits than a uniform draw.",
      ["by optimising a pooled-spread criterion instead of drawing uniformly", "uniformly at random",
       "at the median of each feature", "using anomaly labels"]),
    # ------------------------------------------------------------------ M04
    q("M04", "Deep Isolation Forest (Xu et al. 2023) differs from iForest mainly by",
      "b", "DIF maps the data through many randomly initialised, untrained neural networks and builds "
           "isolation trees in each random representation, so axis-parallel cuts there are non-linear "
           "cuts in the original space.",
      ["training an autoencoder with labels", "isolating points in random non-linear representations",
       "using a gradient-boosted loss", "replacing trees with k-NN"]),
    q("M04", "In the study, Deep IF had low overall AP (0.279) but was the best detector for which families? "
             "(select all)",
      ["a", "c"], "DIF caught 100% of currency mismatch and 94% of FX manipulation. Low AP with distinct "
                  "strengths is why it helps as a fusion partner.",
      ["currency mismatch", "amount spikes", "FX manipulation", "velocity bursts"]),
    q("M04", "ECOD scores a point by",
      "c", "ECOD sums, over features, -log of the empirical tail probability (left, right, or the tail "
           "chosen by skewness) and takes the largest of the three aggregates. No hyperparameters.",
      ["a k-NN distance", "a reconstruction error",
       "summing -log empirical tail probabilities across features", "the depth in a random tree"]),
    q("M04", "ECOD's weakness on payments data follows from its independence assumption. Which anomaly "
             "would it struggle with most?",
      "d", "Feature-by-feature tails cannot see a combination where every value is common but the "
           "combination is rare. A normal amount at a normal hour from a corporate account that is "
           "usually retail-sized needs a joint view.",
      ["an extreme amount", "an extreme FX deviation", "a very high 24h count",
       "a pair of individually common values that never occur together"]),
    q("M04", "FoMo-0D and LLM-based detectors (2024-26) promise zero-shot detection. What does that mean?",
      "a", "They are pretrained on many (synthetic or real) datasets and score a new table without "
           "fitting on it, ideally without hyperparameter tuning. They are promising but still need "
           "validation on your own data.",
      ["scoring a new dataset without training on it", "needing zero anomalies in training data",
       "zero false positives", "running with zero features"]),
    # ------------------------------------------------------------------ M05
    q("M05", "iForest on raw columns (amount, hour, risk tier) scored AP 0.022; on 15 behavioural "
             "features AP 0.698. Why?",
      "b", "Anomalies are deviations from each customer's own normal. A $40k payment is routine for a "
           "corporate and wild for a retail sender; only per-customer features expose that.",
      ["the raw model had too few trees", "most anomalies are only unusual relative to the customer's own history",
       "raw columns contain label leakage", "iForest cannot handle three features"]),
    q("M05", "What makes a feature 'causal' (point-in-time) in this study?",
      "c", "It uses only the current transaction and the same customer's strictly earlier history. "
           "Anything else leaks the future and inflates offline results.",
      ["it is computed with a causal graph", "it is computed after the day closes",
       "it uses only information available when the payment is scored", "it predicts the label"]),
    q("M05", "Which of these features would leak future information? (select all)",
      ["b", "d"], "A customer's mean amount over the whole dataset and 'payments in the next 24h' both "
                  "use data after the scored payment. Expanding means shifted by one and trailing windows are safe.",
      ["expanding mean of the customer's previous amounts", "customer's mean amount over the full dataset",
       "count of the customer's payments in the trailing 24h", "number of payments by the customer in the next 24h"]),
    q("M05", "Amount-spike recall was at most 5% even though spikes are the easiest anomaly to describe. "
             "The whitepaper's diagnosis:",
      "a", "Hundreds of normal rows (about 0.9%) have amount_z > 3, while the median spike sits near z = 3.4-3.8. "
           "In 15 dimensions a single-axis deviation of that size is diluted. A dedicated per-customer z-rule "
           "catches most spikes, at low precision.",
      ["single-axis deviations are diluted among 15 features, and many normals have similar z",
       "spikes were mislabelled", "isolation forests cannot see amounts", "spikes only occur at night"]),
    q("M05", "Why is amount_z_cust filled with the segment median when the customer has fewer than three "
             "past payments?",
      "d", "A cold-start customer has no reliable own baseline. Shrinking toward the segment avoids "
           "huge or undefined z-scores for every new customer.",
      ["to boost recall", "because the median is causal and the mean is not",
       "to hide anomalies", "so new customers get a sensible baseline instead of an undefined or extreme z"]),
    # ------------------------------------------------------------------ M06
    q("M06", "The counterfactual attribution of feature j for an alert is",
      "b", "Reset feature j to a typical (median) value and measure how much the score drops. It is "
           "model-agnostic and reads directly as 'this score is high because of j'.",
      ["the gradient of the score", "the score drop when j is reset to a typical value",
       "the correlation of j with the label", "the depth at which j is split first"]),
    q("M06", "Which two features drove three quarters of the false positives in the study? (select all)",
      ["a", "c"], "new_device (401 of 679) and new_country (109) were the top attribution for 75% of false "
                  "alerts. Novelty is common in normal behaviour: people buy phones and send to new places.",
      ["new_device", "amount_z_cust", "new_country", "fx_deviation"]),
    q("M06", "Leave-one-feature-out raised AP by 0.068 when new_device was removed. What does that imply?",
      "c", "Unsupervised detectors give every feature a vote. A noisy binary flag that is frequently 1 "
           "for normals adds isolation chances for normal rows. Remove it or down-weight it, and use it "
           "as context in triage instead.",
      ["new_device is the most important feature", "the model overfits labels",
       "the feature adds more noise than signal for unsupervised isolation", "AP is unreliable"]),
    q("M06", "DIFFI-style path attributions credit a feature more when it",
      "a", "Splits high in the tree (short paths) that cut the point off from most of the sample earn "
           "the most credit: weight 1/h(x) times split imbalance.",
      ["isolates the point early, in an unbalanced split", "is split near the leaves",
       "has the largest variance", "has the most unique values"]),
    q("M06", "38.7% of alerts were false positives. Which is the best first remedy according to the analysis?",
      "b", "Fix the features. Pruning the noisy novelty flags raised Extended IF AP to 0.804. Raising "
           "the threshold just trades recall for precision.",
      ["double the number of trees", "remove or down-weight the novelty flags that dominate false-alert attributions",
       "switch to ROC-AUC", "label all alerts as true"]),
    # ------------------------------------------------------------------ M07
    q("M07", "Why fuse detector outputs by rank rather than by raw score?",
      "c", "Scores live on different scales and distributions (iForest ~0.3-0.8, ECOD unbounded sums). "
           "Ranks make them comparable without calibration.",
      ["ranks are more accurate", "raw scores leak labels",
       "detectors' score scales are incomparable; ranks put them on one scale", "ranks are faster to compute"]),
    q("M07", "In the whitepaper, max-rank fusion of EIF and DIF reached the highest case-level event recall (0.842). Why "
             "max rather than mean?",
      "a", "Max keeps anything either model ranks highly, so DIF's FX and currency catches survive. Mean "
           "rewards agreement, and DIF's blind spots dilute what EIF found alone.",
      ["the detectors have complementary blind spots, and max keeps each one's strong catches",
       "max always has higher AP", "mean requires labels", "max is equivalent to voting"]),
    q("M07", "Case-level alerting assigns each payment the maximum score within its",
      "d", "Cases are customer-days. One alerted payment sends the whole customer-day to review, which "
           "recovers structuring and velocity events whose individual rows score low.",
      ["country", "beneficiary", "currency", "customer-day"]),
    q("M07", "Case-level alerting lifted Extended IF event recall from 0.613 to",
      0.721, "From row to case: 0.613 to 0.721 for EIF, 0.699 to 0.842 for max-rank EIF+DIF, at the "
             "same 2% budget.", tol=0.005),
    q("M07", "Pruned EIF (no novelty flags) had the best AP (0.804) but lost one family. Which?",
      "b", "Without new_country, a payment to a high-risk corridor the customer never used before loses "
           "its strongest signal. Every feature decision moves recall between families, so report per-family recall.",
      ["structuring", "high-risk corridor", "FX manipulation", "velocity burst"]),
    # ------------------------------------------------------------------ M08
    q("M08", "Why can aggregating rows into customer-days reveal anomalies a row-level detector misses?",
      "c", "Collective patterns are properties of the set: count, total, distinct beneficiaries, share "
           "near the threshold. Aggregation computes exactly those set-level statistics.",
      ["aggregation removes all noise", "aggregation adds labels",
       "the anomaly lives in set-level statistics (count, total, spread), not in any single row",
       "it always reduces the number of features"]),
    q("M08", "A structuring customer-day shows which signature in a group profile? (select all)",
      ["a", "b"], "Many payments in [8k, 10k) and a low coefficient of variation (amounts all similar), "
                  "often to several beneficiaries. The total is high, but its max-over-median ratio is near 1.",
      ["a high share of amounts just under the reporting threshold", "a low coefficient of variation",
       "a very high max-to-median ratio", "a single payment"]),
    q("M08", "Choosing the aggregation window is a trade-off. A window that is too long",
      "b", "A long window dilutes a short burst into a lot of normal activity (lower signal-to-noise) and "
           "delays detection. A window that is too short splits the pattern across buckets.",
      ["always improves recall", "dilutes short bursts and delays detection",
       "makes features non-causal", "removes seasonality automatically"]),
    q("M08", "When a group-level detector flags a customer-day, which payments should go to the analyst?",
      "d", "Group scores say 'this set is odd'. Hand over the set plus within-group attributions (which "
           "rows and which statistics drove it) so the alert is actionable.",
      ["none, the alert is enough", "only the largest payment", "a random payment",
       "the whole set, with the statistics and rows that drove the score"]),
    q("M08", "On the payments data, normal customer-days with 5+ payments almost all land in the group detector's "
             "top 2%. What is the best first fix?",
      "c", "Most days have one payment, so 'busy' is rare and easy to isolate. That is true but not useful. "
           "Expressing size relative to the customer's own typical day keeps the velocity signal and removes "
           "the nuisance. Stratifying by size also removes the effect but destroyed velocity-burst recall "
           "(1.00 to 0.06), because there size is the anomaly.",
      ["add more trees", "drop all multi-payment days",
       "express size relative to the customer's own typical active day", "lower the alert budget"]),
    # ------------------------------------------------------------------ M09
    q("M09", "Daily corridor volumes peak every Friday. A detector that flags every Friday is failing to model",
      "b", "That is expected seasonality. A contextual anomaly is unusual for its context (weekday, "
           "hour, holiday), so the baseline must be conditional on that context.",
      ["trend", "seasonality (context)", "noise", "a level shift"]),
    q("M09", "Why use a rolling median and median seasonal profile rather than means for the baseline?",
      "c", "Medians have a 50% breakdown point: anomalies inside the window do not drag the baseline "
           "toward themselves, so they stay visible in the residual.",
      ["medians are faster", "means are not causal",
       "anomalies would pull a mean baseline toward themselves and hide in the residual",
       "medians remove seasonality"]),
    q("M09", "A CUSUM with k=0.5 (in standard deviations) is tuned to detect fastest a persistent shift of about",
      1.0, "The reference value k is half the shift you care about: k=0.5 sd targets a 1 sd shift. "
           "Spikes are better served by a Shewhart (3-sigma) rule.", tol=0.001),
    q("M09", "Daily counts in a cell have mean 200 and variance 900. Using Poisson tail probabilities would",
      "a", "Poisson assumes variance = mean = 200. Real aggregates are overdispersed, so Poisson "
           "p-values are far too small and flood you with false alarms. Use a negative binomial or an "
           "empirical residual scale.",
      ["produce far too many false alarms", "miss all anomalies", "be exact", "require labels"]),
    q("M09", "On the NYC taxi data, the marathon-night surge shows up at 30-minute resolution, while the "
             "Thanksgiving and blizzard dips are clearest in daily totals. What is the lesson?",
      "b", "Short events need fine aggregation and multi-day events need coarse aggregation, where intraday "
           "noise averages out. Run several aggregation levels, each matched to the time scale of the "
           "anomalies it targets.",
      ["always use the finest resolution", "run several aggregation levels matched to the anomalies' time scales",
       "always use daily totals", "aggregation level does not matter with a robust baseline"]),
    # ------------------------------------------------------------------ M10
    q("M10", "A merchant's ticket sizes change from one mode at $50 to two modes at $10 and $90; the mean "
             "is unchanged. Which tool detects this?",
      "c", "A mean or volume monitor sees nothing. Distribution tests (KS, Wasserstein, MMD) compare the "
           "whole shape.",
      ["a mean control chart", "a count model", "a two-sample distribution test such as KS or MMD",
       "Benford's law"]),
    q("M10", "Under Benford's law, what share of amounts should have leading digit 1? (two decimals)",
      0.301, "P(d) = log10(1 + 1/d); for d=1 that is log10(2) = 0.301.", tol=0.005),
    q("M10", "With 100,000 amounts, a Benford chi-square test gives p < 1e-10 for a legitimate ledger. "
             "What should you use instead?",
      "b", "With huge n, every small deviation is 'significant'. Nigrini's MAD bands (close < 0.006, "
           "acceptable < 0.012, marginal < 0.015) measure the size of the deviation.",
      ["a larger sample", "the mean absolute deviation (MAD) against Nigrini's bands",
       "a t-test on the amounts", "ignore Benford entirely"]),
    q("M10", "Ranking merchants by raw chargeback rate puts tiny merchants (1 chargeback in 20) at the top. "
             "Which fixes address this? (select all)",
      ["a", "c"], "Funnel plots set size-dependent control limits, and empirical-Bayes shrinkage pulls "
                  "small-n rates toward the population. Both separate signal from binomial noise.",
      ["a funnel plot with size-dependent control limits", "rank by raw count of chargebacks only",
       "empirical-Bayes shrinkage of each rate", "drop all merchants with fewer than 10,000 transactions"]),
    q("M10", "In empirical Bayes with a Beta(a, b) prior, the posterior mean rate for k events in n trials is",
      "d", "(a+k)/(a+b+n). With small n it stays near the prior mean a/(a+b); with large n it approaches "
           "the raw rate k/n.",
      ["k/n", "a/(a+b)", "(k+1)/(n+2)", "(a+k)/(a+b+n)"]),
    # ------------------------------------------------------------------ M11
    q("M11", "One corridor x channel x segment cell jumps 6x, yet the grand total moves only ~4%. This is",
      "a", "Masking by aggregation: a small cell's relative change is tiny relative to the total's "
           "natural variability. You must monitor below the total.",
      ["masking by aggregation", "Simpson's paradox", "seasonality", "label leakage"]),
    q("M11", "Why not simply monitor every leaf cell of a large cube with a 3-sigma rule?",
      "c", "Thousands of noisy cells times a per-cell false-alarm rate gives many alarms a day "
           "(multiple testing), and small cells have huge relative noise. Hierarchical scanning and "
           "drill-down concentrate attention.",
      ["leaves are always normal", "it is not causal",
       "multiple testing across thousands of noisy cells produces many false alarms", "it needs labels"]),
    q("M11", "In Adtributor, explanatory power EP_i of element i is",
      "b", "EP_i = (a_i - f_i)/(A - F): the share of the total's deviation from forecast that element i "
           "accounts for. Surprise (JS divergence of shares) then ranks dimensions.",
      ["the element's share of the total", "its share of the total's deviation from forecast",
       "its z-score", "its number of children in the cube"]),
    q("M11", "A mobile-channel outage reduces mobile counts in every corridor. Which explanation is most "
             "succinct (preferred by Adtributor)?",
      "d", "One element in the channel dimension explains everything; listing ten corridors would be "
           "true but not succinct.",
      ["all ten corridors", "all three segments", "the TOTAL", "channel = mobile"]),
    q("M11", "The bank-holiday dip in the synthetic cube should",
      "c", "Known calendar effects belong in the baseline (a holiday regressor or calendar table). "
           "Otherwise every holiday is a false alarm and teaches analysts to ignore the system.",
      ["always be alerted", "be deleted from the data",
       "be modelled in the baseline (calendar effect), not alerted", "be treated as a level shift"]),
    # ------------------------------------------------------------------ M12
    q("M12", "A corridor's volume rises 40% permanently after a new partner launch. What is the right framing?",
      "b", "A level shift is a change point: alert once, confirm the cause, then re-baseline. Treating "
           "every later day as an outlier produces an endless stream of alerts.",
      ["an outlier on every following day", "a change point: detect once, then adapt the baseline",
       "noise", "a collective anomaly per day"]),
    q("M12", "PELT minimises segment cost + penalty x number of change points. Raising the penalty",
      "a", "A larger penalty makes each extra change point costlier, so fewer (only the larger) shifts "
           "are reported. BIC-like penalties scale with sigma^2 log n.",
      ["yields fewer change points", "yields more change points", "has no effect", "makes it non-exact"]),
    q("M12", "Robust Random Cut Forest chooses the cut dimension",
      "c", "With probability proportional to each dimension's range in the node, so irrelevant "
           "low-variance dimensions are rarely cut. iForest picks uniformly.",
      ["uniformly at random", "by information gain",
       "with probability proportional to the dimension's range", "always the first dimension"]),
    q("M12", "What does CoDisp (collusive displacement) add over a plain depth score?",
      "b", "It measures how much the tree changes if x is removed, taking the maximum over x's "
           "ancestors. A small group of colluding anomalies, which masks depth, is still exposed.",
      ["it is faster", "robustness to small groups of colluding anomalies (masking)",
       "it needs no trees", "it uses labels"]),
    q("M12", "A sliding-window detector is refit on the trailing 30 days. A slow drift (+1.2%/day) "
             "can be missed because",
      "d", "The window absorbs the drift: each day is only slightly above the recent past, which already "
           "contains the drift. Compare against a fixed reference period, or use CUSUM on residuals.",
      ["windows cannot be refit", "drift is a point anomaly", "the window is too short to fit a tree",
       "the trailing window keeps re-learning the drifted level as normal"]),
]
