# λ sweep protocol (fixed before any sweep result was seen, 2026-12-05)
Goal: recover microaneurysm sensitivity lost by the full objective (λ∃=λloc=λcf=0.5, k=4) without losing its gains.
Configs (seed 42): λ∃ ∈ {0, 0.1, 0.25} with λloc=λcf=0.5; λ∃=0.25 with λloc=1.0; λ∃=0.25 with k=16; plus existing full (λ∃=0.5).
Selection uses the VALIDATION split only (eval_val.py): maximise validation perceptual QA exact match;
ties within 0.005 broken by validation MA sensitivity. Test numbers of the selected config are then reported,
with seeds 43 and 44 added for the selected config.
Validation MA specificity is not used alone (only 17 MA-negative validation images).
