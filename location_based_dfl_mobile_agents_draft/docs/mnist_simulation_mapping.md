# MNIST Simulation Mapping

**Project:** Location-based Decentralized FL for Mobile Agents

## Important disclaimer

MNIST does **not** contain real road, rain, fog, traffic, GPS, or toll-gate data.  
The mappings below are **analogies** used only to simulate changing environmental data distributions for this draft. Do not claim that MNIST directly represents real traffic or road conditions.

## Environment → transform / partition analogy

| Simulated context | How it is represented on MNIST |
|---|---|
| Normal / dry conditions | Standard MNIST images (`ToTensor` only) |
| Occasional / frequent / moderate rain | Light random noise + vertical streak-like noise |
| Monsoon / waterlogging / flooding | Stronger streak noise, lower contrast, partial band masking |
| Fog / reduced / pollution low visibility | Gaussian blur + reduced contrast |
| Traffic congestion / dense / slow / Hitech traffic | Non-IID digit concentration, fewer effective samples; mild noise |
| Office-hour congestion | Highly skewed digit distribution + more V2V opportunities in-city |
| Narrow roads / old-city narrow roads | Center crop then resize (spatial constraint analogy) |
| Diversions / urban construction | Random affine rotation / translation |
| Refreshed vehicle model | Recently trained / higher `model_version` |

For reporting, the detailed contexts above are grouped into the six Review 2,
slide 13 categories: `normal_dry`, `rain_waterlogging`, `fog_pollution`,
`congestion`, `narrow_roads`, and `diversions_construction`. The simulator
writes a unique-image manifest plus round-aware exposure counts at
initialization. An exposure is one private image used during one round under
the vehicle's active context, so exposure totals are intentionally larger than
unique-image totals.

## Non-IID digit assignment

Each vehicle mostly sees two dominant digits, with a minority of other classes so training remains practical:

| Vehicle | Dominant digits |
|---|---|
| HYD_V1 | 0, 1 |
| HYD_V2 | 1, 2 |
| CHE_V1 | 2, 3 |
| CHE_V2 | 3, 4 |
| DEL_V1 | 4, 5 |
| DEL_V2 | 5, 6 |
| BLR_V1 | 6, 7 |
| BLR_V2 | 7, 8 |
| KOL_V1 | 8, 9 |
| KOL_V2 | 9, 0 |

## City contexts (metadata only)

City profiles in `config/city_profiles.json` list traffic/weather contexts used as cache keys and similarity features. The learning task remains digit classification under the mapped transforms.
