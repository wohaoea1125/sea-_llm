# v80 zero-API teacher quality audit (2026-12-17)

Fixed test set: v79-FDecay checkpoints ep200 (early), ep1000 (mid), ep2000 (late); scenes [96001, 96002, 96003]; gate steps [1, 41]; frozen DDQN jammer; H=10; delta=0; same observation/action masks/branch seeds for all teachers. 18 fixed states, 54 teacher-state evaluations, 3 common-random-number counterfactual trajectories per pair.

## Overall teacher comparison
     teacher  legality  conflict  agreement  positive  delta_mean  delta_median  repro_sign       d_ssr       d_thr   d_efly  d_backlog  latency_ms
   heuristic    1.0000    0.0000     0.5000    0.3333      0.9005        0.0000      0.5833 -62680.8646 639430.6124  -0.8566    -0.6012      0.0531
random_legal    1.0000    0.0000     0.0417    0.5000     -0.4072        0.0208      0.6667  96100.4891 349909.0286   5.6372    -0.3970      0.0939
   zone_soft    1.0000    0.0000     0.3056    0.6667      2.4794        1.1975      0.6111 168325.9256 728291.1435 -11.4194    -0.7614      0.4573

## By stage
     teacher stage  n  positive  delta_mean  agreement  repro_sign
   heuristic early  6    0.8333      4.2596     0.2500      0.8333
   heuristic  late  6    0.1667     -0.0119     0.7917      0.4167
   heuristic   mid  6    0.0000     -1.5461     0.4583      0.5000
random_legal early  6    0.6667     -0.4990     0.0417      1.0000
random_legal  late  6    0.5000     -0.5146     0.0833      0.5000
random_legal   mid  6    0.3333     -0.2079     0.0000      0.5000
   zone_soft early  6    1.0000      5.5207     0.1667      0.8333
   zone_soft  late  6    0.5000      1.4732     0.2917      0.5833
   zone_soft   mid  6    0.5000      0.4441     0.4583      0.4167

## Notes
- All three rule/random teachers produce legal, duplicate-free joint UIDs by construction; the audit measures whether the *counterfactual value* and physical direction are robust, not just schema legality.
- The real-LLM teacher is intentionally not called in v80 (zero API). Its interface, prompt template, JSON schema and budget cap are stored in this directory; API cost is 0 for these rows. See llm_budget_v80.json and src/v80_teacher_api.py for the prepared guarded interface.
- Physical deltas are sums/means over the H=10 counterfactual window relative to the matched student branch; SSR is mean step SSR, throughput and flight energy are window sums, backlog is end-of-window queue (Mb).