# Bayesian Prediction on Integers

How it works (Based on Damaris' flow):

```
[Stimulus] <-- a set of integers with domain [0,10]
    |
    |
    |
[Prediction Error] <-- via Bayesian Model (Dirichlet-Categorical model)
    |
    |
    |
[Somatic State] <-- via Leaky Integrator (artificial cortisol, only spikes with stimuli is novel, otherwise decays)
    |
    |
    |
[Context Gate] <-- Opens if Cortisol > Threshhold (Where our RL policy could potentially be)
    |
    |
    |
[Write in Memory] <-- Stimuli saved, no use right now, but will be useful when RL is involved


Notes: 
- Threshold is a static number (3.5) so if Cortisol > 3.5, context gate opens
- Prediction error is calculated using suprisal formula (-logP(X))
- P(X) is found via dirichlet mean relative to stimuli
```

# Observation
The more rare an integer is = the more it'll keep it in memory

# Output
RNG seed is fixed, so results are deterministic

```
[12, 11, 14, 16, 19, 13, 2, 3, 2, 1, 7] <-- This is a count on how much the stimuli occurs (i.e. "0" occurs 12 times, "1" occurs 11 times, ... )

iteration stimuli  surprise  somatic  context_gate
----------------------------------------------
      0        3     2.398    2.398
      1        7     2.485    3.204
      2        6     2.565    3.526   STORE
      3        4     2.639    3.697   STORE
      4        5     2.708    3.817   STORE
      5        4     2.079    3.225
      6        1     2.833    3.801   STORE
      7       10     2.890    4.031   STORE
      8        3     2.251    3.460
      9        0     2.996    4.034   STORE
     10        0     2.351    3.562   STORE
     11        5     2.398    3.466
     12        2     3.135    4.175   STORE
     13        8     3.178    4.431   STORE
     14        0     2.120    3.449
     15        4     2.159    3.194
     16        4     1.910    2.868
     17        2     2.639    3.499
     18        2     2.269    3.319
     19        4     1.792    2.787
     20        4     1.642    2.478
     21        2     2.079    2.823
     22        5     2.398    3.245
     23        3     2.428    3.401
     24        4     1.609    2.630
     25        5     2.197    2.986
     26        4     1.531    2.427
     27        3     2.251    2.979
     28        3     2.054    2.948
     29        2     2.079    2.964
     30        1     3.020    3.910   STORE
     31        1     2.639    3.812   STORE
     32        7     3.068    4.212   STORE
     33        4     1.587    2.850
     34        4     1.504    2.359
     35       10     3.135    3.843   STORE
     36        3     2.058    3.211
     37        0     2.485    3.448
     38        4     1.494    2.528
     39        7     2.813    3.572   STORE
     40        5     2.322    3.394
     41        6     3.258    4.276   STORE
     42        5     2.179    3.461
     43        1     2.603    3.641   STORE
     44        4     1.522    2.615
     45        5     2.079    2.864
     46        3     2.097    2.956
     47        3     1.981    2.868
     48        2     2.286    3.146
     49        5     2.015    2.959
     50        5     1.914    2.801
     51        3     1.930    2.770
     52        0     2.534    3.365
     53        2     2.213    3.222
     54        2     2.095    3.062
     55        3     1.887    2.806
     56        1     2.595    3.437
     57        4     1.655    2.686
     58        1     2.442    3.248
     59        0     2.457    3.431
     60        4     1.624    2.653
     61       10     3.178    3.974   STORE
     62        0     2.345    3.537   STORE
     63        5     2.001    3.062
     64        3     1.920    2.838
     65        5     1.933    2.784
     66        1     2.398    3.233
     67        2     2.159    3.129
     68        0     2.290    3.229
     69        5     1.897    2.866
     70        3     1.910    2.769
     71        2     2.104    2.935
     72       10     3.033    3.913   STORE
     73        4     1.723    2.897
     74       10     2.833    3.702   STORE
     75        9     4.454    5.565   STORE
     76        0     2.269    3.938   STORE
     77        3     1.912    3.094
     78        8     3.795    4.724   STORE
     79       10     2.708    4.125   STORE
     80        1     2.431    3.669   STORE
     81        2     2.124    3.225
     82        4     1.760    2.727
     83        1     2.346    3.164
     84        1     2.251    3.201
     85        1     2.166    3.127
     86        4     1.741    2.679
     87        3     1.946    2.750
     88        0     2.293    3.117
     89        3     1.897    2.832
     90        2     2.130    2.980
     91        4     1.735    2.629
     92        3     1.862    2.651
     93        2     2.079    2.875
     94        0     2.256    3.118
     95        5     2.098    3.034
     96        0     2.188    3.098
     97       10     2.736    3.666   STORE
     98        4     1.747    2.847
     99        2     2.061    2.915
----------------------------------------------
Stored 26/100 events: [6, 4, 5, 1, 10, 0, 0, 2, 8, 1, 1, 7, 10, 7, 6, 1, 10, 0, 10, 10, 9, 0, 8, 10, 1, 10]

[4, 5, 1, 0, 1, 1, 2, 2, 2, 1, 7] <-- This is a count on how much the stimuli is stored in memory
```

